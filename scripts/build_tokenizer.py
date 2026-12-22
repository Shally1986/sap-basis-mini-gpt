"""Train the byte-level BPE tokenizer from scratch on 100% of the v2 training text.

The v2 training file combines cleaned dataset sections and synthetic KB Q&A. No character cap
is applied to tokenizer training.

Usage (from repo root):
    python scripts/build_tokenizer.py --vocab-size 2048
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from basisllm.data import load_jsonl  # noqa: E402
from basisllm.prompts import build_prompt  # noqa: E402
from basisllm.tokenizer import ByteBPETokenizer, train_bpe  # noqa: E402
from basisllm.utils import write_json  # noqa: E402


def _token_lengths(examples: list[dict], tokenizer: ByteBPETokenizer) -> dict:
    lengths = []
    chars = 0
    for ex in examples:
        prompt_ids = tokenizer.encode(build_prompt(ex["prompt"]))
        completion_ids = tokenizer.encode(ex["response"].rstrip() + "<|end|>")
        lengths.append(len(prompt_ids) + len(completion_ids))
        chars += len(ex["response"])
    ordered = sorted(lengths)
    n = len(ordered)
    return {
        "examples": n,
        "chars_response": chars,
        "mean_tokens_per_example": round(sum(lengths) / max(1, n), 1),
        "p50_tokens": int(ordered[n // 2]) if n else 0,
        "p95_tokens": int(ordered[min(n - 1, int(0.95 * n))]) if n else 0,
        "p99_tokens": int(ordered[min(n - 1, int(0.99 * n))]) if n else 0,
        "max_tokens": int(ordered[-1]) if n else 0,
        "chars_per_token": round(chars / max(1, sum(lengths)), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the byte-level BPE tokenizer on 100% of the v2 training text.")
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "training"))
    parser.add_argument("--synth-eval-dir", default=str(ROOT / "data" / "training_synth_eval"))
    parser.add_argument("--out", default=str(ROOT / "checkpoints" / "tokenizer.json"))
    parser.add_argument("--reports-dir", default=str(ROOT / "reports"))
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--max-chars", type=int, default=0, help="0 = use 100% of training text (no cap)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    train = load_jsonl(data_dir / "train.jsonl")
    val = load_jsonl(data_dir / "val.jsonl")
    test = load_jsonl(data_dir / "test.jsonl")
    synth_test_path = Path(args.synth_eval_dir) / "test.jsonl"
    synth_eval = load_jsonl(synth_test_path) if synth_test_path.exists() else []
    print(f"[tokenizer] loaded {len(train)} train, {len(val)} val, {len(test)} test, {len(synth_eval)} synthetic eval examples")

    texts = [ex["response"] + "\n" + ex["prompt"] for ex in train]
    total_chars = sum(len(t) for t in texts)
    max_chars = args.max_chars if args.max_chars and args.max_chars > 0 else None
    print(f"[tokenizer] training on {total_chars:,} characters with max_chars={max_chars}")
    t0 = time.perf_counter()
    data = train_bpe(texts, vocab_size=args.vocab_size, max_chars=max_chars)
    elapsed = time.perf_counter() - t0
    tokenizer = ByteBPETokenizer(data["vocab"], data["merges"], data["special_tokens"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(args.out)
    print(
        f"[tokenizer] trained in {elapsed:.1f}s | vocab={tokenizer.vocab_size} | merges={len(tokenizer.merges)} "
        f"| saved {args.out}"
    )

    splits = {
        "train": _token_lengths(train, tokenizer),
        "val": _token_lengths(val, tokenizer),
        "test": _token_lengths(test, tokenizer),
    }
    if synth_eval:
        splits["synthetic_unseen_cards"] = _token_lengths(synth_eval, tokenizer)
    stats = {
        "vocab_size": tokenizer.vocab_size,
        "learned_merges": len(tokenizer.merges),
        "base_byte_tokens": 256,
        "special_tokens": tokenizer.special_tokens,
        "training_text_characters": total_chars,
        "max_chars_used": "all (no cap)" if max_chars is None else max_chars,
        "bpe_train_seconds": round(elapsed, 2),
        "splits": splits,
    }
    write_json(Path(args.reports_dir) / "tokenizer_stats.json", stats)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "chars_response"} for k, v in splits.items()}, indent=2))


if __name__ == "__main__":
    main()
