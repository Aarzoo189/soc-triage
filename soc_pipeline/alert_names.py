"""Readable alert titles for display.

Wazuh wraps Suricata alerts in generic titles ("IDS event.", "Multiple IDS alerts for same
id.", ...), so two alerts from different Suricata rules look identical in a table although
they belong to different templates and clusters. For display only, the rule name is added:
  "IDS event."  ->  "IDS event. (SURICATA TLS invalid handshake message)"
The rule name comes from the "Suricata: Alert - <rule>" template with the same signature,
or, for a signature not in the reference data, from the fast.log text in the raw log.
Nothing used for clustering, mapping or scoring changes.
"""

import re

import pandas as pd

SURICATA_PREFIX = "Suricata: Alert - "
FAST_LOG_RULE = re.compile(r"\[\*\*\]\s*\[\d+:\d+:\d+\]\s*(.+?)\s*\[\*\*\]")


def rule_names(templates):
    """{signature id: Suricata rule name} from a table with title and signature columns."""
    named = templates[templates["title"].str.startswith(SURICATA_PREFIX) & (templates["signature"] != "")]
    return dict(zip(named["signature"], named["title"].str[len(SURICATA_PREFIX):]))


def display_title(title, signature, names, raw_text=None):
    """The title, plus the Suricata rule name when the title is a generic Wazuh wrapper."""
    if not isinstance(title, str) or not signature or title.startswith(SURICATA_PREFIX):
        return title
    name = names.get(signature)
    if name is None and isinstance(raw_text, str):
        m = FAST_LOG_RULE.search(raw_text)
        name = m.group(1) if m else None
    return f"{title} ({name})" if name else title


def display_titles(titles, signatures, names, raw_texts=None):
    raw_texts = raw_texts if raw_texts is not None else [None] * len(titles)
    return pd.Series([display_title(t, s, names, r) for t, s, r in zip(titles, signatures, raw_texts)],
                     index=getattr(titles, "index", None))
