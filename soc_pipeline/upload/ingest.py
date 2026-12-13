"""File validation and record extraction for uploaded CSV and PDF files.

Uploaded bytes are only parsed, never executed. A file is accepted by its content, not
its extension: a PDF must start with the %PDF- signature, a CSV must decode as text
with no binary bytes. Every extracted record keeps where it came from (file, page or
row) so findings can be traced back to the evidence.
"""

import csv
import io
import re
import warnings

import pandas as pd

from upload.config import MAX_FILE_MB, MAX_PDF_PAGES, MAX_RECORDS, MIN_PDF_ALERT_LINES

BINARY_SIGNATURES = (b"PK\x03\x04", b"MZ", b"\x7fELF", b"\x1f\x8b", b"Rar!", b"7z\xbc\xaf", b"\xd0\xcf\x11\xe0")
TS_RE = re.compile(r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?"
                   r"|\d{2}/\d{2}/\d{4}[ ,]+\d{2}:\d{2}(?::\d{2})?"
                   r"|[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})")
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
PROVENANCE = ["source_file", "source_ref"]


def validate(name, data):
    """('csv' | 'pdf', None) or (None, reason)."""
    if len(data) == 0:
        return None, "empty file"
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        return None, f"larger than the {MAX_FILE_MB} MB limit"
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    if data[:1024].lstrip().startswith(b"%PDF-"):
        return ("pdf", None) if ext == "pdf" else (None, "content is a PDF but the name does not end in .pdf")
    if ext == "pdf":
        return None, "named .pdf but has no PDF signature"
    if ext not in ("csv", "tsv", "txt"):
        return None, "only .csv, .tsv, .txt and .pdf files are accepted"
    head = data[:65536]
    if head.startswith(BINARY_SIGNATURES) or b"\x00" in head:
        return None, "binary content, not a text CSV"
    return "csv", None


def decode(data):
    for enc in ("utf-8-sig",):
        try:
            return data.decode(enc), "utf-8"
        except UnicodeDecodeError:
            pass
    from charset_normalizer import from_bytes
    best = from_bytes(data[:200_000]).best()
    enc = best.encoding if best else "latin-1"
    return data.decode(enc, errors="replace"), enc


def extract_csv(name, data):
    text, encoding = decode(data)
    sample = text[:65536]
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = "\t" if name.lower().endswith(".tsv") else ","
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        df = pd.read_csv(io.StringIO(text), sep=delimiter, dtype=str, keep_default_na=False,
                         on_bad_lines="warn", nrows=MAX_RECORDS + 1, engine="c")
    skipped = sum(str(w.message).count("Skipping line") for w in caught)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if not (c.startswith("Unnamed:") and (df[c] == "").all())]]
    info = {"kind": "csv", "encoding": encoding, "delimiter": {"\t": "tab"}.get(delimiter, delimiter),
            "rows": int(min(len(df), MAX_RECORDS)), "malformed_lines_skipped": int(skipped),
            "truncated": len(df) > MAX_RECORDS}
    df = df.head(MAX_RECORDS)
    df.insert(0, "source_file", name)
    df.insert(1, "source_ref", [f"row {i + 2}" for i in range(len(df))])  # +2: header line, 1-based
    return df, info


def _table_frames(tables):
    """Joins page tables into frames: a table whose header matches the previous one continues it."""
    frames, header = [], None
    for page_no, rows in tables:
        rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in rows if any(c for c in r)]
        if len(rows) < 2 or len(rows[0]) < 2:
            continue
        if header is not None and len(rows[0]) == len(header) and (rows[0] == header or not _looks_like_header(rows[0])):
            body = rows[1:] if rows[0] == header else rows
            frames[-1].extend((page_no, r) for r in body)
            continue
        header = rows[0]
        frames.append([("header", header)] + [(page_no, r) for r in rows[1:]])
    out = []
    for f in frames:
        header = [h or f"column_{i + 1}" for i, h in enumerate(f[0][1])]
        body = f[1:]
        df = pd.DataFrame([r for _, r in body], columns=header)
        df.insert(0, "source_ref", [f"page {p}, table row {i + 1}" for i, (p, _) in enumerate(body)])
        out.append(df)
    return out


def _looks_like_header(row):
    return not any(TS_RE.search(c) or IP_RE.search(c) for c in row)


def _line_record(line, page_no):
    ts = TS_RE.search(line)
    ips = IP_RE.findall(line)
    rest = IP_RE.sub(" ", line[:ts.start()] + line[ts.end():])
    rest = re.sub(r"(?:->|=>|→)", " ", rest)
    title = re.sub(r"\s{2,}", " ", rest).strip(" -|:,;[]") or None
    return {"source_ref": f"page {page_no}", "timestamp": ts.group(0), "title": title,
            "srcip": ips[0] if ips else None, "dstip": ips[1] if len(ips) > 1 else None, "raw_text": line}


def extract_pdf(name, data):
    """Alert records from a text-based PDF: from its tables if they look like an alert export,
    otherwise from lines that carry a timestamp. Narrative and scanned PDFs give no records."""
    import pdfplumber

    tables, lines, text_chars, excerpt = [], [], 0, []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        n_pages = len(pdf.pages)
        if n_pages > MAX_PDF_PAGES:
            raise ValueError(f"{n_pages} pages: more than the {MAX_PDF_PAGES}-page limit")
        for i, page in enumerate(pdf.pages, 1):
            text = page.extract_text() or ""
            text_chars += len(text.strip())
            if len(excerpt) < 15:
                excerpt += [ln for ln in text.splitlines() if ln.strip()][:15 - len(excerpt)]
            tables += [(i, t) for t in page.extract_tables()]
            lines += [(i, ln.strip()) for ln in text.splitlines() if TS_RE.search(ln)]

    info = {"kind": "pdf", "pages": n_pages, "text_characters": text_chars, "tables": len(tables),
            "timestamped_lines": len(lines), "excerpt": "\n".join(excerpt)[:1500]}
    frames = [f for f in _table_frames(tables) if len(f) >= 2]
    best = max(frames, key=len) if frames else None
    if best is not None and _table_is_alert_export(best):
        df, info["extraction"] = best, "table"
        info["message"] = f"Alert table found ({len(best)} rows, {best.shape[1] - 1} columns)."
    elif len(lines) >= MIN_PDF_ALERT_LINES:
        df = pd.DataFrame([_line_record(ln, p) for p, ln in lines])
        info["extraction"] = "lines"
        info["message"] = (f"No alert table found; {len(df)} lines that start with or contain a timestamp were "
                           "read as alert records (title = the line without its timestamp and IP addresses).")
    else:
        info["extraction"] = "none"
        info["message"] = ("This PDF looks scanned (no text layer). OCR is not enabled yet, so no records could be read."
                           if text_chars < 20 * n_pages else
                           "This PDF reads as a narrative report, not an alert export: it has no alert table and "
                           f"fewer than {MIN_PDF_ALERT_LINES} timestamped lines. Nothing was analysed. Export the "
                           "alerts from the SIEM as CSV instead, or upload a PDF that lists them in a table.")
        return None, info
    df = df.head(MAX_RECORDS).astype(str).replace({"None": ""})
    df.insert(0, "source_file", name)
    return df, info


def _table_is_alert_export(df):
    from upload.mapping import detect
    found = detect(df.drop(columns=["source_ref"]))
    return "title" in found and ("timestamp" in found or "srcip" in found)
