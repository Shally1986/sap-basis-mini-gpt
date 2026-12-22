"""Build and train a clean, public-safe chat model using ONLY MIT synthetic Q&A.

No Hugging Face dataset text and no v2 dataset-derived weights are used here. Training data is
the committed synthetic Q&A in ``knowledge/synthetic/`` (derived only from the curated cards).

Steps:
  1. Combine synthetic train + test pairs (2,000 total), split ~90/10 per card for train/val.
  2. Train a fresh byte-level BPE tokenizer on the clean training text only (no cap).
  3. Write a mini-model config (context 1024) and train via basisllm.train.train_from_config.
  4. Checkpoint + tokenizer are saved to models/clean_mini/ (committed to GitHub).

Usage:
    python scripts/train_clean_chat.py
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from basisllm.data import load_jsonl  # noqa: E402
from basisllm.prompts import build_prompt  # noqa: E402
from basisllm.tokenizer import ByteBPETokenizer, train_bpe  # noqa: E402
from basisllm.train import train_from_config  # noqa: E402
from basisllm.utils import write_json  # noqa: E402

SYNTH_DIR = ROOT / "knowledge" / "synthetic"
CLEAN_DATA = ROOT / "data" / "clean_chat"
MODEL_DIR = ROOT / "models" / "clean_mini"
CONFIG_PATH = CLEAN_DATA / "config.yaml"


def to_row(r: dict) -> dict:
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
        "source_card_id": r["source_card_id"],
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    pairs = load_jsonl(SYNTH_DIR / "train.jsonl") + load_jsonl(SYNTH_DIR / "test_unseen_cards.jsonl")
    print(f"[clean] loaded {len(pairs)} synthetic pairs (all 26 cards)")
    by_card: dict[str, list[dict]] = defaultdict(list)
    for r in pairs:
        by_card[r["source_card_id"]].append(r)
    rng = random.Random(1337)
    train_rows: list[dict] = []
    val_rows: list[dict] = []
    for cid in sorted(by_card):
        items = list(by_card[cid])
        rng.shuffle(items)
        n_val = max(1, round(len(items) * 0.1))
        val_rows.extend(to_row(x) for x in items[:n_val])
        train_rows.extend(to_row(x) for x in items[n_val:])
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    write_jsonl(CLEAN_DATA / "train.jsonl", train_rows)
    write_jsonl(CLEAN_DATA / "val.jsonl", val_rows)
    print(f"[clean] split: {len(train_rows)} train / {len(val_rows)} val (stratified per card)")

    # Fresh tokenizer trained only on clean synthetic training text.
    texts = [r["response"] + "\n" + r["prompt"] for r in train_rows]
    total_chars = sum(len(t) for t in texts)
    bpe = train_bpe(texts, vocab_size=2048, max_chars=None)
    tok = ByteBPETokenizer(bpe["vocab"], bpe["merges"], bpe["special_tokens"])
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tok.save(MODEL_DIR / "tokenizer.json")
    print(f"[clean] tokenizer trained on {total_chars:,} chars -> vocab {tok.vocab_size}, {len(tok.merges)} merges")

    def token_stats(rows: list[dict]) -> dict:
        lengths = [len(tok.encode(build_prompt(r["prompt"]))) + len(tok.encode(r["response"].rstrip() + "<|end|>")) for r in rows]
        ordered = sorted(lengths)
        n = len(ordered)
        return {
            "examples": n,
            "mean_tokens": round(sum(lengths) / max(1, n), 1),
            "p95_tokens": int(ordered[min(n - 1, int(0.95 * n))]) if n else 0,
            "max_tokens": int(ordered[-1]) if n else 0,
        }

    config = {
        "name": "clean_mini",
        "model": {
            "block_size": 1024,
            "n_layer": 6,
            "n_head": 4,
            "n_embd": 256,
            "mlp_hidden": 704,
            "dropout": 0.1,
            "bias": False,
            "tie_weights": True,
        },
        "train": {
            "batch_size": 8,
            "max_epochs": 14,
            "lr": 0.001,
            "min_lr_ratio": 0.1,
            "warmup_steps": 40,
            "weight_decay": 0.1,
            "grad_clip": 1.0,
            "eval_interval": 30,
            "patience": 4,
            "seed": 1337,
            "out_dir": str(MODEL_DIR.relative_to(ROOT)).replace("\\", "/"),
            "device": "auto",
            "dtype": "bf16",
            "log_every": 20,
        },
        "data": {
            "data_dir": str(CLEAN_DATA.relative_to(ROOT)).replace("\\", "/"),
            "tokenizer_path": str((MODEL_DIR / "tokenizer.json").relative_to(ROOT)).replace("\\", "/"),
        },
    }
    CONFIG_PATH.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    meta = {
        "name": "BasisMini Clean Mini Chat",
        "source": "knowledge/synthetic/{train,test_unseen_cards}.jsonl (MIT, derived only from knowledge/basis_kb.yaml)",
        "dataset_text_used": False,
        "split": {"train": len(train_rows), "val": len(val_rows), "per_card_val_fraction": 0.1},
        "tokenizer": {"vocab_size": tok.vocab_size, "merges": len(tok.merges), "train_chars": total_chars},
        "token_stats": {"train": token_stats(train_rows), "val": token_stats(val_rows)},
        "config_path": str(CONFIG_PATH.relative_to(ROOT)).replace("\\", "/"),
    }
    write_json(ROOT / "reports" / "clean_model_data.json", meta)
    print(f"[clean] token stats: {meta['token_stats']}")

    summary = train_from_config(str(CONFIG_PATH))
    print(f"[clean] trained: best={summary['best']} params={summary['model_parameters_millions']}M time={summary['wall_time_sec']}s")


if __name__ == "__main__":
    main()
