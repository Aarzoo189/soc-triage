# Research results

All severity numbers are out-of-environment (leave-one-environment-out). Sources: `soc_outputs/severity/<run>/<evaluation dir>/`.

## Severity: headline

| model | scored on | ROC-AUC env mean | PR-AUC without dirb/wpscan | macro-F1 | H/C precision (late stage) | H/C recall (late stage) | late-stage in top-K: model | late-stage in top-K: template prior | late-stage in top-K: Wazuh level | incident precision (late) | incident recall (late) | incident precision, Wazuh same budget |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1 (28 features) | original labels | 0.988 | 0.13 | 0.387 | 0.081 | 0.043 | 623 | 286 | 23 | 0.138 | 0.188 | 0.068 |
| v1 (28 features) | refined labels | 0.999 | 0.358 | 0.396 | 0.03 | 0.36 | 229 | 283 | 5 | 0.07 | 0.41 | 0.033 |
| v2 (50 features) | original labels | 0.989 | 0.148 | 0.395 | 0.077 | 0.044 | 638 | 287 | 24 | 0.162 | 0.213 | 0.068 |
| v2 (50 features) | refined labels | 0.999 | 0.448 | 0.403 | 0.034 | 0.443 | 282 | 285 | 6 | 0.088 | 0.494 | 0.034 |
| v2 trained on refined labels | original labels | 0.987 | 0.177 | 0.427 | 0.097 | 0.026 | 386 | 267 | 17 | 0.137 | 0.258 | 0.055 |
| v2 trained on refined labels | refined labels | 1.0 | 0.564 | 0.474 | 0.091 | 0.568 | 361 | 269 | 4 | 0.091 | 0.735 | 0.027 |

## Severity: rare-phase PR-AUC (phase vs benign)

| model | scored on | PR-AUC network_scans | PR-AUC service_scans | PR-AUC webshell | PR-AUC cracking | PR-AUC reverse_shell | PR-AUC privilege_escalation | PR-AUC service_stop | PR-AUC dnsteal |
|---|---|---|---|---|---|---|---|---|---|
| v1 (28 features) | original labels | 0.011 | 0.407 | 0.122 | 0.019 | 0.006 | 0.197 | 0.028 | 0.018 |
| v1 (28 features) | refined labels | 0.008 | 0.456 | 0.192 | 0.001 | 0.038 | 0.226 | 0.028 | 0.0 |
| v2 (50 features) | original labels | 0.012 | 0.528 | 0.137 | 0.02 | 0.048 | 0.329 | 0.08 | 0.018 |
| v2 (50 features) | refined labels | 0.009 | 0.596 | 0.215 | 0.004 | 0.328 | 0.38 | 0.079 | 0.0 |
| v2 trained on refined labels | original labels | 0.031 | 0.618 | 0.082 | 0.017 | 0.055 | 0.32 | 0.019 | 0.021 |
| v2 trained on refined labels | refined labels | 0.03 | 0.698 | 0.13 | 0.031 | 0.371 | 0.373 | 0.019 | 0.001 |

## Severity: label-rule sensitivity (2x / 5x / 10x enrichment rule)

**PR-AUC without dirb/wpscan** (rows: rule used for training; columns: labels used for scoring)

| trained with rule | original labels | refined labels (5x rule) | refined labels (2x rule) | refined labels (10x rule) |
|---|---|---|---|---|
| 2x | 0.172 | 0.498 | 0.223 | 0.663 |
| 5x | 0.177 | 0.564 | 0.246 | 0.736 |
| 10x | 0.155 | 0.546 | 0.209 | 0.759 |

**macro-F1** (rows: rule used for training; columns: labels used for scoring)

| trained with rule | original labels | refined labels (5x rule) | refined labels (2x rule) | refined labels (10x rule) |
|---|---|---|---|---|
| 2x | 0.45 | 0.499 | 0.476 | 0.514 |
| 5x | 0.427 | 0.474 | 0.449 | 0.486 |
| 10x | 0.446 | 0.513 | 0.476 | 0.531 |

**H/C precision (late stage)** (rows: rule used for training; columns: labels used for scoring)

| trained with rule | original labels | refined labels (5x rule) | refined labels (2x rule) | refined labels (10x rule) |
|---|---|---|---|---|
| 2x | 0.077 | 0.032 | 0.059 | 0.031 |
| 5x | 0.097 | 0.091 | 0.096 | 0.085 |
| 10x | 0.14 | 0.136 | 0.139 | 0.129 |

**H/C recall (late stage)** (rows: rule used for training; columns: labels used for scoring)

| trained with rule | original labels | refined labels (5x rule) | refined labels (2x rule) | refined labels (10x rule) |
|---|---|---|---|---|
| 2x | 0.049 | 0.478 | 0.071 | 0.586 |
| 5x | 0.026 | 0.568 | 0.049 | 0.681 |
| 10x | 0.025 | 0.561 | 0.047 | 0.687 |

**incident recall (late)** (rows: rule used for training; columns: labels used for scoring)

| trained with rule | original labels | refined labels (5x rule) | refined labels (2x rule) | refined labels (10x rule) |
|---|---|---|---|---|
| 2x | 0.205 | 0.506 | 0.251 | 0.6 |
| 5x | 0.258 | 0.735 | 0.338 | 0.855 |
| 10x | 0.219 | 0.639 | 0.286 | 0.8 |

## Severity: feature ablation (original labels)

| variant | roc_auc | pr_auc | env_roc_auc_mean | macro_f1 | high_critical | hc_precision_late | late_recall_hc | pr_auc_network_scans | pr_auc_service_scans | pr_auc_dirb | pr_auc_wpscan | pr_auc_webshell | pr_auc_cracking | pr_auc_reverse_shell | pr_auc_privilege_escalation | pr_auc_service_stop | pr_auc_dnsteal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1 (28 features, rerun) | 0.998 | 0.999 | 0.988 | 0.387 | 7656 | 0.081 | 0.043 | 0.011 | 0.407 | 1.0 | 0.997 | 0.122 | 0.019 | 0.006 | 0.197 | 0.028 | 0.018 |
| v1 + dns | 0.998 | 0.999 | 0.988 | 0.383 | 7881 | 0.082 | 0.044 | 0.01 | 0.39 | 1.0 | 0.996 | 0.118 | 0.019 | 0.005 | 0.166 | 0.029 | 0.018 |
| v1 + web | 0.998 | 0.999 | 0.989 | 0.409 | 8112 | 0.089 | 0.049 | 0.01 | 0.516 | 1.0 | 0.998 | 0.125 | 0.019 | 0.038 | 0.247 | 0.089 | 0.018 |
| v1 + auth | 0.998 | 0.999 | 0.988 | 0.384 | 7955 | 0.072 | 0.039 | 0.01 | 0.416 | 1.0 | 0.997 | 0.125 | 0.021 | 0.005 | 0.238 | 0.042 | 0.017 |
| v1 + seq | 0.998 | 0.999 | 0.989 | 0.377 | 7757 | 0.085 | 0.045 | 0.011 | 0.461 | 1.0 | 0.997 | 0.128 | 0.02 | 0.017 | 0.298 | 0.046 | 0.019 |
| v2 without template_id | 0.998 | 0.999 | 0.989 | 0.406 | 8196 | 0.08 | 0.045 | 0.011 | 0.5 | 1.0 | 0.998 | 0.128 | 0.02 | 0.029 | 0.232 | 0.128 | 0.018 |
| v2 without cluster | 0.998 | 0.999 | 0.989 | 0.394 | 8265 | 0.079 | 0.045 | 0.011 | 0.522 | 1.0 | 0.998 | 0.131 | 0.021 | 0.047 | 0.316 | 0.036 | 0.018 |
| v2 without ATT&CK features | 0.998 | 0.999 | 0.989 | 0.397 | 8146 | 0.086 | 0.048 | 0.011 | 0.524 | 1.0 | 0.998 | 0.129 | 0.02 | 0.054 | 0.293 | 0.029 | 0.018 |
| burst features only | 0.997 | 0.999 | 0.982 | 0.277 | 7561 | 0.068 | 0.035 | 0.01 | 0.039 | 1.0 | 0.97 | 0.1 | 0.019 | 0.0 | 0.005 | 0.0 | 0.017 |

## Labels: alerts keeping their attack label (enrichment rule)

| phase | 2 | 5 | 10 |
|---|---|---|---|
| cracking | 2576 | 162 | 112 |
| dirb | 1688619 | 1688032 | 1688018 |
| dnsteal | 4747 | 44 | 5 |
| network_scans | 1079 | 859 | 322 |
| privilege_escalation | 357 | 317 | 284 |
| reverse_shell | 28 | 12 | 12 |
| service_scans | 2178 | 2159 | 1712 |
| service_stop | 21 | 21 | 17 |
| webshell | 89 | 80 | 65 |
| wpscan | 55566 | 55511 | 55463 |

## Clustering: fair comparison

| configuration | clusters | noise_templates | silhouette_all_templates | ari_alerts | v_measure_alerts | ari_templates | v_measure_templates |
|---|---|---|---|---|---|---|---|
| HDBSCAN (DBCV rule: mcs=3, ms=1) | 33 | 19 | 0.435 | 0.776 | 0.648 | 0.016 | 0.285 |
| KMeans (silhouette rule: k=44) | 44 | 0 | 0.546 | 0.768 | 0.64 | 0.022 | 0.295 |
| Agglomerative (silhouette rule: k=44) | 44 | 0 | 0.571 | 0.776 | 0.651 | 0.02 | 0.283 |
| KMeans (k=33, as in the earlier comparison) | 33 | 0 | 0.484 | 0.772 | 0.639 | 0.016 | 0.268 |
| Agglomerative (k=33, as in the earlier comparison) | 33 | 0 | 0.487 | 0.8 | 0.685 | 0.023 | 0.278 |
| Ceiling: one group per template | 165 | 0 |  | 0.66 | 0.558 | 0.0 | 0.26 |

## Analyst cards: automatic checks

| condition | cards | cards_with_ungrounded | ungrounded_items | name_mismatches | mapped_recall | triage_specificity | fields_complete | median_seconds | mean_chars | primary |
|---|---|---|---|---|---|---|---|---|---|---|
| facts-only (no LLM) | 34 | 0 | 0 | 0 | 1.0 | 0.882 | 1.0 | 0.0 | 669.471 | False |
| titles only (v1) | 34 | 20 | 40 | 15 | 0.078 | 0.037 | 1.0 |  | 744.088 | False |
| v1 mistral:7b | 34 | 0 | 0 | 1 | 0.698 | 0.307 | 1.0 |  | 838.618 | False |
| v2 llama3.1:8b | 34 | 0 | 0 | 0 | 0.654 | 0.55 | 1.0 | 27.536 | 1312.147 | False |
| v2 mistral:7b | 34 | 0 | 0 | 0 | 0.648 | 0.294 | 1.0 | 26.546 | 1105.059 | True |
| v2 mistral:7b, no ATT&CK knowledge | 34 | 4 | 4 | 5 | 0.8 | 0.275 | 1.0 | 30.608 | 1141.206 | False |
| v2 qwen2.5:7b | 34 | 2 | 2 | 0 | 0.791 | 0.694 | 1.0 | 29.637 | 1335.529 | False |
