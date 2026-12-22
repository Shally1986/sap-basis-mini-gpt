"""Build plots and reports/summary.json from training, evaluation and retrieval artifacts.

Usage (from repo root):
    python scripts/make_report.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from basisllm.reporting import build_report_summary  # noqa: E402


def main() -> None:
    summary = build_report_summary()
    print("[report] training v2:", list(summary["training"]))
    for name, info in summary["training"].items():
        print(f"[report] {name}: params={info['params_m']}M best={info['best']} time={info['wall_time_sec']}s")
    for name, info in summary["evaluation"].items():
        print(f"[report] {name} real eval: {info['splits']}")
    for name, info in summary["synthetic_unseen_card_evaluation"].items():
        print(f"[report] {name} synthetic unseen-card eval: {info['splits']}")
    print("[report] retrieval:", summary["retrieval_evaluation"])
    print("[report] v1 eval:", summary.get("v1_evaluation"))


if __name__ == "__main__":
    main()
