"""Exports the Part A alert table (alerts_normalized_labeled.parquet) as CSV, for viewing.

Writes to dataset_csv\\:
  alerts_normalized_labeled.csv         all 2,655,236 alerts x 40 columns (about 2.6 GB;
                                        Excel shows only the first 1,048,576 rows)
  alerts_normalized_labeled_sample.csv  up to 1,000 alerts per (environment, attack phase),
                                        small enough to open fully in Excel

The full file is written one Parquet row group at a time, so memory stays low.

Run:  python export_dataset_csv.py                (both files)
      python export_dataset_csv.py --sample-only  (only the sample)
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import os
import sys
import time

import pandas as pd
import pyarrow.parquet as pq

from common import ALERTS_PARQUET, PROJECT_DIR

OUT_DIR = os.path.join(PROJECT_DIR, "dataset_csv")
FULL_CSV = os.path.join(OUT_DIR, "alerts_normalized_labeled.csv")
SAMPLE_CSV = os.path.join(OUT_DIR, "alerts_normalized_labeled_sample.csv")
SAMPLE_PER_GROUP = 1000


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    f = pq.ParquetFile(ALERTS_PARQUET)
    rows = 0
    with open(FULL_CSV, "w", encoding="utf-8-sig", newline="") as out:  # BOM: Excel reads UTF-8 correctly
        for g in range(f.num_row_groups):
            part = f.read_row_group(g).to_pandas()
            part.to_csv(out, index=False, header=(g == 0))
            rows += len(part)
            print(f"  row group {g + 1}/{f.num_row_groups}: {rows:,} rows", flush=True)
    print(f"full CSV: {rows:,} rows, {os.path.getsize(FULL_CSV) / 1e9:.2f} GB in {time.time() - t0:.0f}s")


def write_sample():
    df = pd.read_parquet(ALERTS_PARQUET)
    shuffled = df.sample(frac=1, random_state=42)
    keep = shuffled.groupby(["scenario", "attack_phase"]).cumcount() < SAMPLE_PER_GROUP
    sample = shuffled[keep].sort_values(["scenario", "timestamp_epoch"])
    sample.to_csv(SAMPLE_CSV, index=False, encoding="utf-8-sig")
    print(f"sample CSV: {len(sample):,} rows, {os.path.getsize(SAMPLE_CSV) / 1e6:.0f} MB, "
          f"{sample['scenario'].nunique()} environments, {sample['attack_phase'].nunique()} phase labels")


if __name__ == "__main__":
    if "--sample-only" not in sys.argv:
        main()
    write_sample()
