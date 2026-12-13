"""Limits and locations for Upload & Analyze (edit here to change them)."""

import os

from common import OUT_DIR

UPLOAD_DIR = os.path.join(OUT_DIR, "uploads")
HDBSCAN_MODEL = os.path.join(OUT_DIR, "hdbscan_model.joblib")

MAX_FILE_MB = 50            # per uploaded file
MAX_FILES = 10              # per upload session
MAX_RECORDS = 200_000       # alert records per session, all files together
MAX_PDF_PAGES = 300

# A record needs this many alert-like lines in a PDF's text before it counts as an alert export.
MIN_PDF_ALERT_LINES = 3

# Unknown template -> existing cluster only if HDBSCAN's membership strength and the cosine
# similarity to the closest template of that cluster both reach these values.
APPROX_MIN_STRENGTH = 0.5
APPROX_MIN_SIMILARITY = 0.80
# Templates above this id are upload templates the model never saw (it treats them as missing).
UNSEEN_TEMPLATE_BASE = 100_000

EMBED_BATCH = 64
MAX_CARDS = 8               # LLM investigation summaries per click
RAW_CHARS = 4000            # raw log characters kept per alert
