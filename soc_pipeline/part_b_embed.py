"""Part B - semantic embedding of alert templates.

The embedding text is built from rule-level fields only (title, Wazuh groups, MITRE
technique/tactic) plus the Suricata signature id, so every alert fired by the same
rule has the same vector. The unit being embedded is therefore the alert *template*,
and this script embeds each distinct template once instead of all 2.65M alerts.

Outputs: templates.csv, template_embeddings.npy, alert_template_ids.npy (one template
id per alert, in parquet row order) and template_phase_counts.csv.

Run:  python part_b_embed.py
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import os
import time

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize

from common import (ALERT_TEMPLATE_IDS, ALERTS_PARQUET, TEMPLATE_EMBEDDINGS,
                    TEMPLATE_PHASE_COUNTS, TEMPLATES_CSV)

MODEL_NAME = "all-MiniLM-L6-v2"
# Weight of the one-hot Suricata-signature block relative to the unit-length semantic
# block. The two blocks are concatenated and the result is L2-normalised exactly once.
SIGNATURE_WEIGHT = 1.0
MISSING_TITLE = "Untitled alert"

TEXT_COLS = ["title", "wazuh_groups", "mitre_technique", "mitre_tactic"]


def build_semantic_text(df):
    """Vectorised text template: '<title>. Tags: a, b. MITRE: technique (tactic).'"""
    title = df["title"].fillna("").str.strip()
    title = title.where(title != "", MISSING_TITLE)
    title = title.where(title.str.endswith((".", "!", "?")), title + ".")

    groups = df["wazuh_groups"].fillna("").str.strip()
    tags = (" Tags: " + groups.str.replace("|", ", ", regex=False) + ".").where(groups != "", "")

    technique = df["mitre_technique"].fillna("").str.strip()
    tactic = df["mitre_tactic"].fillna("").str.strip()
    tactic_part = (" (" + tactic.str.replace("|", ", ", regex=False) + ")").where(tactic != "", "")
    mitre = (" MITRE: " + technique + tactic_part + ".").where(technique != "", "")

    return title + tags + mitre


def main():
    t0 = time.time()
    df = pd.read_parquet(ALERTS_PARQUET, columns=TEXT_COLS + [
        "component_category", "rule_signature_id", "attack_phase", "detector_source"])
    n_alerts = len(df)
    print(f"loaded {n_alerts:,} alerts")

    n_missing_title = int((df["title"].fillna("").str.strip() == "").sum())
    print(f"alerts with no title (embedded as '{MISSING_TITLE}.'): {n_missing_title:,}")

    df["semantic_text"] = build_semantic_text(df)
    # The signature id is an identity feature only for Suricata alerts.
    is_suricata = (df["component_category"] == "ids_suricata") & df["rule_signature_id"].notna()
    df["signature"] = df["rule_signature_id"].where(is_suricata, "")

    template_ids, template_keys = pd.factorize(
        pd.MultiIndex.from_frame(df[["semantic_text", "signature"]]), sort=True)
    df["template_id"] = template_ids
    n_templates = len(template_keys)
    print(f"distinct templates: {n_templates}")

    grouped = df.groupby("template_id", sort=True)
    templates = grouped.agg(
        semantic_text=("semantic_text", "first"),
        signature=("signature", "first"),
        title=("title", "first"),
        wazuh_groups=("wazuh_groups", "first"),
        mitre_technique=("mitre_technique", "first"),
        mitre_tactic=("mitre_tactic", "first"),
        detector_source=("detector_source", "first"),
        component_category=("component_category", "first"),
        n_alerts=("semantic_text", "size"),
    ).reset_index()
    assert templates["n_alerts"].sum() == n_alerts
    # the text fields must be constant within a template for 'first' to be faithful
    for col in TEXT_COLS + ["component_category"]:
        assert (grouped[col].nunique(dropna=False) == 1).all(), f"{col} varies inside a template"

    phase_counts = pd.crosstab(df["template_id"], df["attack_phase"])
    templates["dominant_phase"] = phase_counts.idxmax(axis=1).to_numpy()
    templates["dominant_phase_share"] = (phase_counts.max(axis=1) / phase_counts.sum(axis=1)).round(4).to_numpy()

    signature_ids = sorted(s for s in templates["signature"].unique() if s)
    sig_to_idx = {s: i for i, s in enumerate(signature_ids)}
    print(f"distinct Suricata signature ids: {len(signature_ids)}")

    model = SentenceTransformer(MODEL_NAME)
    unique_texts = templates["semantic_text"].drop_duplicates().tolist()
    text_emb = model.encode(unique_texts, normalize_embeddings=True, show_progress_bar=False)
    text_to_row = {t: i for i, t in enumerate(unique_texts)}
    semantic = text_emb[[text_to_row[t] for t in templates["semantic_text"]]]

    onehot = np.zeros((n_templates, len(signature_ids)), dtype=np.float32)
    for row, sig in enumerate(templates["signature"]):
        if sig:
            onehot[row, sig_to_idx[sig]] = 1.0

    embeddings = normalize(np.hstack([semantic, SIGNATURE_WEIGHT * onehot]), norm="l2")
    embeddings = embeddings.astype(np.float32)

    assert not np.isnan(embeddings).any()
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5)
    assert len(np.unique(embeddings, axis=0)) == n_templates, "two templates share a vector"

    np.save(TEMPLATE_EMBEDDINGS, embeddings)
    np.save(ALERT_TEMPLATE_IDS, template_ids.astype(np.int32))
    templates.to_csv(TEMPLATES_CSV, index=False)
    phase_counts.to_csv(TEMPLATE_PHASE_COUNTS)

    top = templates.sort_values("n_alerts", ascending=False).head(5)
    print(f"embeddings: {embeddings.shape}  ({semantic.shape[1]} semantic + {onehot.shape[1]} signature dims)")
    print("largest templates:")
    for _, r in top.iterrows():
        print(f"  {r['n_alerts']:>9,} ({r['n_alerts'] / n_alerts:6.2%})  {r['dominant_phase']:>7} "
              f"{r['dominant_phase_share']:.1%}  {r['semantic_text'][:70]}")
    print(f"saved to {os.path.dirname(TEMPLATES_CSV)} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
