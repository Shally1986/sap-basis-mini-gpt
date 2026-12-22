"""Download and prepare the local SAP Basis dataset for training.

Usage (from repo root):
    python scripts/prepare_data.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from basisllm.data_prep import download_parquet, prepare_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Download, clean and split the SAP Basis dataset.")
    parser.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "processed"))
    parser.add_argument("--reports-dir", default=str(ROOT / "reports"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    raw_path = download_parquet(Path(args.raw_dir), force=args.force_download)
    stats = prepare_dataset(raw_path, Path(args.out_dir), Path(args.reports_dir), seed=args.seed)
    print("[data] source rows:", stats["source_rows"])
    print("[data] kept rows:", stats["rows_after_cleaning"])
    print(
        "[data] dropped -> empty=%d short=%d pii=%d bad_title=%d duplicate=%d"
        % (
            stats["dropped_empty"],
            stats["dropped_short"],
            stats["dropped_pii"],
            stats["dropped_bad_title"],
            stats["dropped_duplicate"],
        )
    )
    print("[data] pii drops by kind:", stats["pii_drops_by_kind"])
    print("[data] split counts:", stats["split_counts"])
    print("[data] split fractions:", stats["split_fractions"])
    print("[data] split groups:", stats["split_groups_count"])
    print("[data] chars:", stats["chars"])
    print("[data] long sections:", stats["long_sections"])
    print("[data] words:", stats["words"])
    print("[data] sample titles:", stats["sample_titles"][:5])


if __name__ == "__main__":
    main()
