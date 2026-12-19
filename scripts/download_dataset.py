"""Standalone dataset acquisition helper script for CreditGuard."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.data_loader import download_uci_dataset, prepare_dataset


def main() -> None:
    print("Checking / downloading UCI Default of Credit Card Clients dataset...")
    xls_path = download_uci_dataset()
    print(f"Raw Excel dataset ready at: {xls_path}")
    df, report = prepare_dataset()
    print(f"Cleaned dataset saved: {len(df):,} rows x {df.shape[1]} columns")
    print(f"Observed default rate: {report['target_distribution']['default_rate_pct']:.2f}%")


if __name__ == "__main__":
    main()
