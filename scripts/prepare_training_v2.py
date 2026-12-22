"""Build the v2 LLM training files: full cleaned dataset sections + synthetic KB Q&A.

Inputs:
  data/processed/{train,val,test}.jsonl      real cleaned dataset sections (no length cap)
  knowledge/synthetic/train.jsonl             synthetic Q&A from the 22 training cards
  knowledge/synthetic/test_unseen_cards.jsonl synthetic Q&A from 4 held-out cards

Outputs (all local, gitignored):
  data/training/train.jsonl                   real train + synthetic train (shuffled)
  data/training/val.jsonl                     real validation sections (for early stopping)
  data/training/test.jsonl                    real held-out test sections
  data/training_synth_eval/test.jsonl         synthetic Q&A for 4 unseen cards (LLM eval only)
  data/training/meta.json
  reports/training_data_v2.json               committed summary

Usage:
    python scripts/prepare_training_v2.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from basisllm.data import load_jsonl  # noqa: E402
from basisllm.utils import write_json  # noqa: E402


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def to_synthetic_row(r: dict) -> dict:
    return {
        "id": r["id"],
        "group": f"synthetic_{r['source_card_id']}",
        "title": f"[Synthetic Q&A] {r['source_card_title']}",
        "prompt": r["question"],
        "response": r["answer"],
        "source": "synthetic_kb",
        "synthetic": True,
        "generator": r.get("generator", ""),
        "model": r.get("model", ""),
        "source_card_id": r.get("source_card_id", ""),
    }


def stats_for(rows: list[dict]) -> dict:
    chars = [len(r["response"]) for r in rows]
    return {
        "examples": len(rows),
        "response_chars_total": int(sum(chars)),
        "response_chars_mean": round(sum(chars) / max(1, len(chars)), 1),
        "response_chars_max": int(max(chars, default=0)),
        "synthetic_examples": sum(1 for r in rows if r.get("synthetic")),
        "real_examples": sum(1 for r in rows if not r.get("synthetic")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare v2 training data (full dataset + synthetic Q&A).")
    parser.add_argument("--processed-dir", default=str(ROOT / "data" / "processed"))
    parser.add_argument("--synthetic-dir", default=str(ROOT / "knowledge" / "synthetic"))
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "training"))
    parser.add_argument("--synth-eval-dir", default=str(ROOT / "data" / "training_synth_eval"))
    parser.add_argument("--reports-dir", default=str(ROOT / "reports"))
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    processed = Path(args.processed_dir)
    synth_dir = Path(args.synthetic_dir)
    out_dir = Path(args.out_dir)
    synth_eval_dir = Path(args.synth_eval_dir)

    real_train = load_jsonl(processed / "train.jsonl")
    real_val = load_jsonl(processed / "val.jsonl")
    real_test = load_jsonl(processed / "test.jsonl")
    syn_train = load_jsonl(synth_dir / "train.jsonl")
    syn_test = load_jsonl(synth_dir / "test_unseen_cards.jsonl")

    for row in real_train + real_val + real_test:
        row["source"] = "dataset_parquet"
        row["synthetic"] = False

    syn_train_rows = [to_synthetic_row(r) for r in syn_train]
    syn_test_rows = [to_synthetic_row(r) for r in syn_test]

    train_rows = real_train + syn_train_rows
    rng = random.Random(args.seed)
    rng.shuffle(train_rows)

    write_jsonl(out_dir / "train.jsonl", train_rows)
    write_jsonl(out_dir / "val.jsonl", real_val)
    write_jsonl(out_dir / "test.jsonl", real_test)
    write_jsonl(synth_eval_dir / "test.jsonl", syn_test_rows)

    meta = {
        "version": 2,
        "seed": args.seed,
        "train": stats_for(train_rows),
        "val": stats_for(real_val),
        "test": stats_for(real_test),
        "synthetic_test_unseen_cards": stats_for(syn_test_rows),
        "sources": {
            "real_dataset_parquet": {"train": len(real_train), "val": len(real_val), "test": len(real_test)},
            "synthetic_kb_qa": {"train": len(syn_train_rows), "test_unseen_cards": len(syn_test_rows)},
        },
        "synthetic_in_train_generators": {
            "procedural": sum(1 for r in syn_train_rows if r.get("generator") == "procedural"),
            "opencode_free_model": sum(1 for r in syn_train_rows if r.get("generator") == "opencode_free_model"),
        },
        "notes": [
            "Real dataset sections include all kept rows (no 12,000-character cap).",
            "Synthetic Q&A is derived only from 22 training cards; 4 holdout cards are excluded from synthetic training.",
            "Validation/test for LLM early stopping and real-section metrics use real dataset sections only.",
            "Synthetic unseen-card Q&A is a separate LLM evaluation set, not used for early stopping.",
        ],
    }
    (out_dir / "meta.json").parent.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "meta.json", meta)
    write_json(Path(args.reports_dir) / "training_data_v2.json", meta)
    print("[train-v2] train:", meta["train"])
    print("[train-v2] val:", meta["val"])
    print("[train-v2] test:", meta["test"])
    print("[train-v2] synthetic unseen-card test:", meta["synthetic_test_unseen_cards"])
    print("[train-v2] sources:", meta["sources"], meta["synthetic_in_train_generators"])


if __name__ == "__main__":
    main()
