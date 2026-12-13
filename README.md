# SOC-Triage

SOC-Triage turns Wazuh, Suricata and AMiner alerts into a ranked, explained queue. It runs on one laptop; alert data is not sent to any external service.

![Upload & Analyze on the demo file](docs/upload_overview.png)

## What it does

1. **Normalises** alerts from the three detectors onto one 40-field schema.
2. **Groups** them: 2.66 million alerts reduce to 165 templates and 33 HDBSCAN clusters.
3. **Maps** templates to MITRE ATT&CK with a reviewed table that gives a reason for every row.
4. **Explains** each cluster with an analyst card written by a local language model and checked against its source facts.
5. **Ranks** every alert as Critical, High, Medium or Low with a gradient-boosted model.
6. **Shows** the results in a Streamlit dashboard, where you can also upload your own CSV or PDF alert export.

## Quick start

Developed and tested with Python 3.11 on Windows 11 with 16 GB of memory.

```bash
git clone https://github.com/Aarzoo189/soc-triage.git
cd soc-triage
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cd soc_pipeline
python -m streamlit run dashboard.py
```

Open http://localhost:8501 and upload [`demo_upload/demo_alerts.csv`](demo_upload/README.md). The trained models are included. The first run downloads the MiniLM text-embedding model (about 90 MB).

A fresh clone shows only **Upload & Analyze**. The Overview, Alert queue, Clusters and Ask pages need the full data set (see *Rebuild everything*).

To check the installation, run this from the repository root:

```bash
python soc_pipeline/tests/test_demo.py
```

### Optional: new cards and written answers

Severity scores, groups and ATT&CK mappings work without a language model. New cards and the assistant's written answers need:

- [Ollama](https://ollama.com), running, with `ollama pull mistral:7b`
- the ATT&CK file [`enterprise-attack.json`](https://github.com/mitre/cti/blob/master/enterprise-attack/enterprise-attack.json), saved as `soc_outputs/mitre/enterprise-attack.json`

## Results

Every alert is scored by a model that never saw its network (leave-one-environment-out, eight networks of AIT-ADS). *Late-stage* means the foothold and objective phases of the attack.

| | Original labels | Refined labels |
|---|---:|---:|
| Late-stage alerts in the data | 14,590 | 636 |
| High and Critical alerts (queue size) | 3,972 | 3,972 |
| Late-stage alerts in the queue: SOC-Triage | 386 | 361 |
| Late-stage alerts in the queue: template-frequency baseline | 267 | 269 |
| Late-stage alerts in the queue: Wazuh rule level | 17 | 4 |
| Precision of the queue | 9.7% | 9.1% |
| Recall of late-stage alerts | 2.6% | 56.8% |

AIT-ADS labels alerts by time window. The refined labels keep an attack label only if the alert's template is at least five times more frequent during the attack than in attack-free time. All tables are in [`RESULTS.md`](soc_outputs/research_results/RESULTS.md).

## Limitations

- About nine in ten High and Critical alerts are not late-stage attacks. Treat the tiers as a reading order, not a verdict.
- The refined labels are a heuristic based on templates, which favours models that know the template. Read both columns.
- DNS exfiltration is not detected, and password cracking is ranked poorly.
- Beyond about 15,000 alerts, the template-frequency baseline finds more late-stage alerts than the model (refined labels).
- The evaluation covers one simulated data set with one attack plan.
- The included model was trained on all eight networks, so its result on the demo file shows the workflow, not its accuracy.
- The grounding check catches invented values, not true values used in the wrong place. Cards need a human reader.

## Rebuild everything

1. Download the [AIT Alert Data Set](https://zenodo.org/records/8263181). Put the 16 alert files in `AI-SOC-TRIAGE/ait_ads/` and `labels.csv` in `AI-SOC-TRIAGE/`.
2. Save `enterprise-attack.json` as described above and start Ollama.
3. From `soc_pipeline/`, run `run_pipeline.bat`, or the scripts in the order it lists.
4. For the model shown in the dashboard, then run:

```bash
python part_a_label_refinement.py
python part_f_severity_v2.py --labels=refined
python part_f_final_model_v2.py
```

Training takes a few hours on a laptop, and the outputs need several gigabytes.

## Repository layout

| Path | Contents |
|---|---|
| `soc_pipeline/` | Pipeline (`part_a` to `part_f`), dashboard, upload package, tests |
| `soc_outputs/` | Trained models, templates, clusters, ATT&CK mapping, cards, result tables |
| `demo_upload/` | Demo alert file, answer key and walk-through |
| `docs/` | Screenshots |

## Licence and credits

The licence for the code has not been chosen yet. Third-party data keeps its own terms:

- **AIT Alert Data Set**, by M. Landauer, F. Skopik and M. Wurzenberger, [Zenodo 8263181](https://zenodo.org/records/8263181), CC BY 4.0. `demo_upload/` and the files in `soc_outputs/` are derived from it. The demo file holds one hour of alerts with Wazuh column names and added test rows.
- **MITRE ATT&CK®**. © The MITRE Corporation. This work is reproduced and distributed with the permission of The MITRE Corporation. See the [terms of use](https://attack.mitre.org/resources/legal-and-branding/terms-of-use/).
