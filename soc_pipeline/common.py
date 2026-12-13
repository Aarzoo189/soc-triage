"""Shared paths and helpers for the SOC triage pipeline (local version)."""

import os

# The soc_triage conda env pairs MKL with an OpenMP runtime it cannot use: any BLAS
# call (e.g. a matrix product) crashes the interpreter unless MKL runs single-threaded.
# Must be set before numpy is imported, so every script imports this module first.
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(PROJECT_DIR, "AI-SOC-TRIAGE", "ait_ads")
LABELS_CSV = os.path.join(PROJECT_DIR, "AI-SOC-TRIAGE", "labels.csv")
OUT_DIR = os.path.join(PROJECT_DIR, "soc_outputs")

# Part A outputs
ALERTS_PARQUET = os.path.join(OUT_DIR, "alerts_normalized_labeled.parquet")
PART_A_REPORT = os.path.join(OUT_DIR, "part_a_report.json")

# Part B outputs
TEMPLATES_CSV = os.path.join(OUT_DIR, "templates.csv")
TEMPLATE_EMBEDDINGS = os.path.join(OUT_DIR, "template_embeddings.npy")
ALERT_TEMPLATE_IDS = os.path.join(OUT_DIR, "alert_template_ids.npy")
TEMPLATE_PHASE_COUNTS = os.path.join(OUT_DIR, "template_phase_counts.csv")

# Part C outputs
TEMPLATE_UMAP = os.path.join(OUT_DIR, "template_umap.npy")
SWEEP_CSV = os.path.join(OUT_DIR, "cluster_sweep.csv")
TEMPLATE_CLUSTERS_CSV = os.path.join(OUT_DIR, "template_clusters.csv")
ALERT_CLUSTER_LABELS = os.path.join(OUT_DIR, "alert_cluster_labels.npy")
CLUSTER_SUMMARY_CSV = os.path.join(OUT_DIR, "cluster_summary.csv")
PART_C_REPORT = os.path.join(OUT_DIR, "part_c_report.json")

EXPECTED_SCENARIOS = {"fox", "harrison", "russellmitchell", "santos",
                      "shaw", "wardbeck", "wheeler", "wilson"}
DETECTORS = ("aminer", "wazuh")

# Alert count published with the AIT Alert Data Set; the raw files must match it.
EXPECTED_RAW_TOTAL = 2_655_821

SEED = 42


def assign_attack_phase(ts, starts, ends, attacks):
    """Label each timestamp with the attack window(s) of its scenario that contain it.

    Labels are time-window based: an alert inside a window gets that attack's name
    whether or not the attack caused it. Overlapping windows are joined with '|'.
    A missing timestamp gives 'unknown' rather than silently counting as benign.
    """
    ts = np.asarray(ts, dtype=np.float64)
    out = np.full(len(ts), "benign", dtype=object)
    missing = np.isnan(ts)
    out[missing] = "unknown"
    if len(starts) == 0:
        return out
    within = (ts[:, None] >= starts[None, :]) & (ts[:, None] <= ends[None, :])
    for i in np.flatnonzero(within.any(axis=1)):
        out[i] = "|".join(attacks[within[i]])
    return out


# Part C evaluation outputs
EVAL_DIR = os.path.join(OUT_DIR, "evaluation")

# Part D (MITRE ATT&CK mapping) inputs and outputs
MITRE_DIR = os.path.join(OUT_DIR, "mitre")
ATTACK_JSON = os.path.join(MITRE_DIR, "enterprise-attack.json")
CURATED_MAPPING_CSV = os.path.join(PROJECT_DIR, "soc_pipeline", "mitre_curated_mapping.csv")
TEMPLATE_MITRE_CSV = os.path.join(MITRE_DIR, "template_mitre.csv")
CLUSTER_MITRE_CSV = os.path.join(MITRE_DIR, "cluster_mitre_profile.csv")
PART_D_REPORT = os.path.join(MITRE_DIR, "part_d_report.json")
MITRE_BASELINES_CSV = os.path.join(MITRE_DIR, "baselines.csv")

# Part E (RAG + local LLM) outputs
RAG_DIR = os.path.join(OUT_DIR, "rag")
OLLAMA_URL = "http://localhost:11434"
RAG_MODEL = "mistral:7b"

# Part F (severity classifier) outputs
SEVERITY_DIR = os.path.join(OUT_DIR, "severity")
# Severity run shown in the dashboard: the v2 model trained on refined labels (run_v2_refined) when
# it exists; set SOC_SEVERITY_MODEL=v1 to show the original v1 run (files directly in SEVERITY_DIR).
_V2_RUN = os.path.join(SEVERITY_DIR, "run_v2_refined")
ACTIVE_SEVERITY_DIR = (SEVERITY_DIR if os.environ.get("SOC_SEVERITY_MODEL", "").lower() == "v1"
                       or not os.path.exists(os.path.join(_V2_RUN, "alert_severity.parquet")) else _V2_RUN)
REFINED_LABELS_PARQUET = os.path.join(OUT_DIR, "labels_refined", "refined_labels.parquet")
