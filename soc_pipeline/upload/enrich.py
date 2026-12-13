"""Analysis of normalised upload alerts with the trained research components (inference only).

1. Template  - Part B key (semantic text + Suricata signature). Known key -> its template id.
2. Embedding - only for unknown templates: Part B's MiniLM text vector + 29-d signature one-hot,
               L2-normalised (413-d), cached in memory by text so a template is embedded once.
3. Cluster   - known template: its Part C cluster. Unknown: hdbscan.approximate_predict on the
               saved Part C model, accepted only if membership strength and similarity to the
               cluster's closest template are high enough; otherwise unassigned. The optional
               upload clustering gives remaining unknowns their own U-ids (never Part C ids).
4. ATT&CK    - known template: the Part D mapping. Unknown: "unknown" (or the technique the
               alert itself carries, marked as such); never inferred.
5. Severity  - Part F final model (v2 with refined labels when final_model_v2.joblib exists,
               else v1) through score_new_alerts.model_features and score_new_alerts.predict. Unknown templates get ids above UNSEEN_TEMPLATE_BASE,
               which the model treats as missing (as it does -1), while the burst features still
               count each unknown template separately. Alerts without a timestamp are not scored.
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import threading

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize as l2_normalize

from common import SEVERITY_DIR, TEMPLATE_CLUSTERS_CSV, TEMPLATE_EMBEDDINGS, TEMPLATE_MITRE_CSV
from part_b_embed import MODEL_NAME, SIGNATURE_WEIGHT, build_semantic_text
from part_f_severity import ALERT_COLUMNS
from score_new_alerts import MODEL_PATH, V2_INPUT_COLUMNS, model_features, predict
from upload import sessions
from upload.config import (APPROX_MIN_SIMILARITY, APPROX_MIN_STRENGTH, EMBED_BATCH, HDBSCAN_MODEL,
                           UNSEEN_TEMPLATE_BASE)

_lock = threading.Lock()
_resources = {}
_embedding_cache = {}  # (semantic text, signature) -> 413-d vector; this process only, never written to disk


def resources():
    """Reference tables and models, loaded once per process and shared by every session."""
    with _lock:
        if not _resources:
            known = pd.read_csv(TEMPLATE_CLUSTERS_CSV, keep_default_na=False)
            mitre = pd.read_csv(TEMPLATE_MITRE_CSV, keep_default_na=False).set_index("template_id")
            title_key = known["title"].str.strip().str.rstrip(".").tolist()
            counts = pd.Series(title_key).value_counts()
            _resources.update(
                known=known, mitre=mitre,
                lookup={(t, s): i for t, s, i in zip(known["semantic_text"], known["signature"], known["template_id"])},
                title_lookup={k: i for k, i in zip(title_key, known["template_id"]) if counts[k] == 1},
                signatures=sorted(s for s in known["signature"].unique() if s),
                embeddings=np.load(TEMPLATE_EMBEDDINGS),
                bundle=joblib.load(MODEL_PATH),
                hdbscan=joblib.load(HDBSCAN_MODEL),
                aminer_categories=dict(zip(known.loc[known["detector_source"] == "aminer", "title"],
                                           known.loc[known["detector_source"] == "aminer", "component_category"])),
            )
        return _resources


def embedder():
    with _lock:
        if "embedder" not in _resources:
            from sentence_transformers import SentenceTransformer
            _resources["embedder"] = SentenceTransformer(MODEL_NAME, device="cpu")
        return _resources["embedder"]


def template_keys(alerts):
    text = build_semantic_text(alerts)
    is_suricata = (alerts["component_category"] == "ids_suricata") & alerts["rule_signature_id"].notna()
    signature = alerts["rule_signature_id"].where(is_suricata, "").fillna("")
    return text, signature


def embed_templates(texts, signatures, progress=None):
    """413-d Part B vectors for (text, signature) pairs."""
    r = resources()
    todo = [k for k in dict.fromkeys(zip(texts, signatures)) if k not in _embedding_cache]
    if todo:
        model = embedder()
        for start in range(0, len(todo), EMBED_BATCH):
            batch = todo[start:start + EMBED_BATCH]
            semantic = model.encode([t for t, _ in batch], batch_size=EMBED_BATCH, normalize_embeddings=True)
            onehot = np.zeros((len(batch), len(r["signatures"])), dtype=np.float32)
            for row, (_, sig) in enumerate(batch):
                if sig in r["signatures"]:  # a signature never seen in Part B has no column: all zeros
                    onehot[row, r["signatures"].index(sig)] = 1.0
            vectors = l2_normalize(np.hstack([semantic, SIGNATURE_WEIGHT * onehot]), norm="l2")
            for key, v in zip(batch, vectors):
                _embedding_cache[key] = v.astype(np.float32)
            if progress:
                progress(min(start + EMBED_BATCH, len(todo)) / len(todo))
    return np.array([_embedding_cache[k] for k in zip(texts, signatures)], dtype=np.float32).reshape(-1, 413)


def assign_existing_clusters(vectors):
    """approximate_predict on the Part C model, with a similarity check against the cluster's templates."""
    import hdbscan
    r = resources()
    if len(vectors) == 0:
        return np.zeros(0, int), np.zeros(0), np.zeros(0), np.zeros(0, int)
    labels, strength = hdbscan.approximate_predict(r["hdbscan"], vectors)
    sims = vectors @ r["embeddings"].T
    ref = r["known"].sort_values("template_id")["cluster"].to_numpy()
    nearest = sims.argmax(axis=1)
    best_in_cluster = np.array([sims[i, ref == lab].max() if lab >= 0 else np.nan for i, lab in enumerate(labels)])
    accepted = (labels >= 0) & (strength >= APPROX_MIN_STRENGTH) & (best_in_cluster >= APPROX_MIN_SIMILARITY)
    return np.where(accepted, labels, -1), strength, sims.max(axis=1), nearest


def analyze(session_id, progress=lambda step, frac: None):
    r = resources()
    alerts = sessions.read_parquet(session_id, "normalized.parquet")
    progress("Matching templates", 0.05)
    text, signature = template_keys(alerts)
    keys = pd.DataFrame({"semantic_text": text, "signature": signature})
    template_id = np.array([r["lookup"].get(k, -1) for k in zip(text, signature)], dtype=np.int64)
    match_type = np.where(template_id >= 0, "exact", "none").astype(object)
    # fallback for exports without rule groups, signatures or ATT&CK columns: the title alone,
    # accepted only when it belongs to exactly one known template
    titles = alerts["title"].fillna("").str.strip().str.rstrip(".")
    by_title = np.array([r["title_lookup"].get(k, -1) for k in titles], dtype=np.int64)
    fallback = (template_id < 0) & (by_title >= 0)
    template_id[fallback] = by_title[fallback]
    match_type[fallback] = "title"
    known = template_id >= 0
    if fallback.any():  # detector and category of a title match come from its template when the upload lacks them
        tpl = r["known"].set_index("template_id").reindex(template_id[fallback])
        for col in ("detector_source", "component_category"):
            current = alerts.loc[fallback, col]
            alerts.loc[fallback, col] = current.where(current.notna(), tpl[col].replace("", None).to_numpy())
        text, signature = text.copy(), signature.copy()
        text[fallback] = tpl["semantic_text"].to_numpy()
        signature[fallback] = tpl["signature"].to_numpy()

    # ---- unknown templates: embed once each, try the existing clusters
    unk = keys[~known].drop_duplicates().reset_index(drop=True)
    unk["template_uid"] = UNSEEN_TEMPLATE_BASE + np.arange(len(unk))
    progress(f"Embedding {len(unk)} unknown templates", 0.15)
    vectors = embed_templates(unk["semantic_text"].tolist(), unk["signature"].tolist(),
                              lambda f: progress(f"Embedding {len(unk)} unknown templates", 0.15 + 0.35 * f))
    progress("Assigning unknown templates to existing clusters", 0.55)
    approx, strength, nearest_sim, nearest = assign_existing_clusters(vectors)
    known_titles = r["known"].sort_values("template_id")["title"].to_numpy()
    unk["approx_cluster"] = approx
    unk["approx_strength"] = strength
    unk["nearest_known_similarity"] = nearest_sim
    unk["nearest_known_template"] = [int(i) for i in nearest] if len(unk) else []
    unk["nearest_known_title"] = known_titles[nearest] if len(unk) else []
    unk["upload_cluster"] = -1
    sessions.write_parquet(session_id, "unknown_templates.parquet", unk)
    np.save(sessions.path(session_id, "unknown_embeddings.npy"), vectors)

    uid_of = {(t, s): u for t, s, u in zip(unk["semantic_text"], unk["signature"], unk["template_uid"])}
    model_tid = np.where(known, template_id, [uid_of.get(k, -1) for k in zip(text, signature)])
    ref_cluster = r["known"].set_index("template_id")["cluster"].reindex(template_id).to_numpy()
    approx_of = dict(zip(unk["template_uid"], unk["approx_cluster"]))

    res = pd.DataFrame({"alert_uid": alerts["alert_uid"], "template_id": model_tid, "known_template": known,
                        "match_type": match_type, "semantic_text": text, "signature": signature})
    res["cluster"] = np.where(known, np.nan_to_num(ref_cluster, nan=-1), [approx_of.get(t, -1) for t in model_tid]).astype(int)
    res["cluster_source"] = np.where(known, "reference", np.where(res["cluster"] >= 0, "approximate", "unassigned"))
    res["upload_cluster"] = -1

    # ---- ATT&CK: Part D for known templates only
    progress("Looking up ATT&CK mappings", 0.6)
    m = r["mitre"].reindex(np.where(known, template_id, -999))
    in_alert = alerts["has_native_mitre"].fillna(False).to_numpy(dtype=bool)
    res["basis"] = np.where(known, m["basis"].to_numpy(), np.where(in_alert, "in_alert_only", "unknown"))
    res["technique_ids"] = np.where(known, m["technique_ids"].to_numpy(), alerts["mitre_id"].fillna("").to_numpy())
    res["technique_names"] = np.where(known, m["technique_names"].to_numpy(),
                                      alerts["mitre_technique"].fillna("").to_numpy())
    res["tactics"] = np.where(known, m["tactics"].to_numpy(), alerts["mitre_tactic"].fillna("").to_numpy())
    res["justification"] = np.where(
        known, m["justification"].to_numpy(),
        np.where(res["basis"] == "in_alert_only",
                 "Template not in the reference mapping; the technique shown is the one the alert itself carries "
                 "(not reviewed).",
                 "Template not in the reference mapping: no ATT&CK mapping (unknown, not 'no adversary behaviour')."))

    # ---- Part F severity
    progress("Scoring severity with the final model", 0.7)
    has_time = alerts["timestamp_epoch"].notna().to_numpy()
    cols = ["p_attack", "attack_log_odds", "predicted_phase", "severity", "attack_stage", "tier"]
    bundle = r["bundle"]
    phase_cols = [f"p_{p}" for p in bundle["phases"]]
    for c in cols + phase_cols:
        res[c] = np.nan
    res["tier"] = "not scored"
    res["predicted_phase"] = ""
    burst_cols = [c for c in bundle["columns"] if c.startswith(("src_", "tpl_", "host_"))]
    if has_time.any():
        a = alerts.loc[has_time, ALERT_COLUMNS + V2_INPUT_COLUMNS].copy()
        for f in ("is_dedup_summary", "is_training_mode"):
            a[f] = a[f].astype("float")
        a["severity_level"] = a["severity_level"].astype("float")
        # model input for unknown templates: id above the base (treated as missing) and cluster -2 -> -1 (missing)
        model_cluster = np.where(known[has_time], np.nan_to_num(ref_cluster[has_time], nan=-1), -2).astype(int)
        feats = model_features(a, model_tid[has_time], model_cluster, r["mitre"], bundle)
        pred = predict(feats, bundle)
        if "p_attack_calibrated" in pred:
            res.loc[has_time, "p_attack_calibrated"] = pred["p_attack_calibrated"].to_numpy()
        for c in cols + phase_cols:
            res.loc[has_time, c] = pred[c].to_numpy()
        for c in burst_cols:
            res.loc[has_time, c] = feats[c].to_numpy()

    reasons = []
    for k, t, d, s in zip(known, has_time, alerts["detector_source"].isin(["wazuh", "aminer"]), alerts["srcip"].notna()):
        why = ([] if k else ["template not seen in training"]) + ([] if t else ["no timestamp: not scored"]) \
            + ([] if d else ["detector not Wazuh/AMiner"]) + ([] if s else ["no source IP"])
        reasons.append("; ".join(why))
    res["reliability_notes"] = reasons
    res["reliability"] = np.where(~has_time, "not scored",
                                  np.where(known & alerts["detector_source"].isin(["wazuh", "aminer"]).to_numpy(),
                                           "normal", "reduced"))
    res["group"] = group_keys(res)
    sessions.write_parquet(session_id, "results.parquet", res)
    progress("Done", 1.0)
    return res


def group_keys(res):
    """Investigation group per alert; Part C ids and upload ids are kept apart."""
    out = np.where(res["cluster_source"] == "reference",
                   np.where(res["cluster"] >= 0, "C" + res["cluster"].astype(str), "C-noise"),
                   np.where(res["cluster_source"] == "approximate", "C" + res["cluster"].astype(str) + "~",
                            np.where(res["upload_cluster"] >= 0, "U" + res["upload_cluster"].astype(str), "unassigned")))
    return out


def group_label(key, cards=None):
    if key == "C-noise":
        label = "Reference unclustered templates"
    elif key == "unassigned":
        label = "Unknown templates, unassigned"
    elif key.endswith("~"):
        label = f"Cluster {key[1:-1]} (approx., new templates)"
    elif key.startswith("U"):
        label = f"Upload group {key}"
    else:
        label = f"Cluster {key[1:]}"
    card = (cards or {}).get(key)
    return f"{label}: {card['card']['title']}" if card else label


def cluster_unknowns(session_id, min_cluster_size=2):
    """Upload-only HDBSCAN over the session's unassigned unknown templates -> U1, U2, ...
    Separate from Part C: the research model and its cluster ids are not touched."""
    import hdbscan
    unk = sessions.read_parquet(session_id, "unknown_templates.parquet")
    vectors = np.load(sessions.path(session_id, "unknown_embeddings.npy"))
    todo = (unk["approx_cluster"] < 0).to_numpy()
    unk["upload_cluster"] = -1
    if todo.sum() >= max(3, min_cluster_size):
        labels = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=1,
                                 metric="euclidean").fit(vectors[todo]).labels_
        unk.loc[todo, "upload_cluster"] = np.where(labels >= 0, labels + 1, -1)
    sessions.write_parquet(session_id, "unknown_templates.parquet", unk)
    res = sessions.read_parquet(session_id, "results.parquet")
    res["upload_cluster"] = res["template_id"].map(dict(zip(unk["template_uid"], unk["upload_cluster"]))).fillna(-1).astype(int)
    res["cluster_source"] = np.where(res["known_template"], "reference",
                                     np.where(res["cluster"] >= 0, "approximate",
                                              np.where(res["upload_cluster"] >= 0, "upload", "unassigned")))
    res["group"] = group_keys(res)
    sessions.write_parquet(session_id, "results.parquet", res)
    return int((unk["upload_cluster"] > 0).sum()), int(unk.loc[unk["upload_cluster"] > 0, "upload_cluster"].nunique())
