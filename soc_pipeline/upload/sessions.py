"""Upload sessions: one isolated folder per upload under soc_outputs/uploads/<session id>/.

  meta.json            files, sizes, validation statistics, field mapping, timings
  files/               the uploaded files as received (never executed)
  normalized.parquet   alerts in the Part A schema
  results.parquet      templates, clusters, ATT&CK and Part F predictions per alert
  cards.json           LLM investigation summaries
"""

import json
import os
import re
import secrets
import shutil
from datetime import datetime, timezone

import pandas as pd

from upload.config import UPLOAD_DIR

ID_RE = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")


def _dir(session_id):
    if not ID_RE.match(session_id or ""):  # session ids are generated here; anything else is refused
        raise ValueError(f"invalid session id: {session_id!r}")
    return os.path.join(UPLOAD_DIR, session_id)


def create(name):
    session_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
    os.makedirs(os.path.join(_dir(session_id), "files"))
    save_meta(session_id, {"id": session_id, "name": name, "status": "created",
                           "created": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    return session_id


def path(session_id, name):
    return os.path.join(_dir(session_id), name)


def save_file(session_id, filename, data):
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(filename))[:120] or "upload"
    dst = os.path.join(_dir(session_id), "files", safe)
    with open(dst, "wb") as f:
        f.write(data)
    return dst


def load_meta(session_id):
    with open(path(session_id, "meta.json"), encoding="utf-8") as f:
        return json.load(f)


def save_meta(session_id, meta):
    tmp = path(session_id, "meta.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)
    os.replace(tmp, path(session_id, "meta.json"))


def update_meta(session_id, **fields):
    meta = load_meta(session_id)
    meta.update(fields)
    save_meta(session_id, meta)
    return meta


def list_sessions():
    if not os.path.isdir(UPLOAD_DIR):
        return []
    out = []
    for name in sorted(os.listdir(UPLOAD_DIR), reverse=True):
        if ID_RE.match(name) and os.path.exists(os.path.join(UPLOAD_DIR, name, "meta.json")):
            out.append(load_meta(name))
    return out


def delete(session_id):
    """Removes the session folder: uploaded files and everything derived from them."""
    shutil.rmtree(_dir(session_id))


def read_parquet(session_id, name, columns=None):
    p = path(session_id, name)
    return pd.read_parquet(p, columns=columns) if os.path.exists(p) else None


def write_parquet(session_id, name, df):
    tmp = path(session_id, name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path(session_id, name))


def load_json(session_id, name, default=None):
    p = path(session_id, name)
    if not os.path.exists(p):
        return default
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save_json(session_id, name, obj):
    tmp = path(session_id, name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path(session_id, name))
