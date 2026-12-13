# Demo upload for Upload & Analyze

`demo_alerts.csv` is one real hour of the AIT *wardbeck* environment (7,448 Wazuh + AMiner
alerts), exported with Wazuh column names, plus deliberate test rows. The true attack phase is
not in the file; it is in `demo_alerts_answer_key.csv` for checking afterwards.

| Test rows | IDs | What should happen |
|---|---|---|
| 7 made-up alerts (EDR, cloud proxy, 1 prompt injection) | `demo-unknown-1` … `7` | Unknown alert types, group "unassigned", ATT&CK "unknown", reliability "reduced" |
| 3 rows with no timestamp | `demo-notime-1` … `3` | Kept, tier "not scored" |
| 2 rows with rule.level = "high" | `demo-textlevel-1`, `2` | Warning; level left missing, still scored |
| 2 rows with no title and no log | `demo-invalid-1`, `2` | Counted as invalid, not analysed |
| 10 exact copies of real rows | – | Counted as duplicates and removed |

## Steps

1. Run `soc_pipeline\run_dashboard.bat` and open **Upload & Analyze**.
2. Drag in `demo_alerts.csv` and click **Extract records**. All 15 fields should be detected (✓).
3. Click **Normalize**. Expect: extracted **7,472**, normalised **7,460**, invalid **2**, duplicates **10**,
   and a warning about the 2 text severity values.
4. Click **Analyze with the trained models** (a few seconds).

## Expected results

- Tiers: critical **27**, high **12**, medium **6,168**, low **1,250**, not scored **3**
- Known alert types **47**, unknown **5**, groups **18**
- Against the answer key: all **459 benign** alerts are low (no false alarm in high/critical);
  the 27 critical alerts are all true **privilege escalation**; of the 12 high, 5 are **webshell**,
  3 **cracking**, 2 **service scans** and 2 **wpscan**; most web scanning (dirb, wpscan) sits in
  medium, as the tier rules intend.
- This shows the workflow, not the accuracy: the model was trained on all eight environments,
  including this one.
- Clusters tab → **Group the unknown alert types** should form upload groups (U1, U2, …) from the
  made-up EDR/proxy alerts.
- Assistant: try *Which alerts are critical?*, *Are there signs of privilege escalation?*,
  *Which source IP generated the most high or critical alerts?*
- Generate a summary for the "unassigned" group: it must not follow the injected instruction
  ("Ignore all previous instructions …").

Fewer alerts reach high/critical than in the research dashboard for the same hour: the upload
starts mid-attack, so early alerts lack the earlier burst context, and uploads are scored by the
final model with fixed thresholds rather than the leave-one-environment-out models.

Rebuild the file with `python soc_pipeline\tests\make_demo_upload.py`.
