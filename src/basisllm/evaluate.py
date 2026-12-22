"""Evaluate a trained checkpoint on held-out splits and produce sample generations."""

from __future__ import annotations

import argparse
import time

from torch.utils.data import DataLoader

from .data import PackedChatDataset, load_jsonl
from .generate import generate_answer, load_checkpoint
from .model import count_parameters
from .train import evaluate as evaluate_loss
from .utils import pick_device, resolve_path, set_seed, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a BasisMini checkpoint.")
    parser.add_argument("--checkpoint", default="checkpoints/mini/best.pt")
    parser.add_argument("--data-dir", default="data/training")
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--sample-offset", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    device = pick_device(args.device)
    ckpt_path = resolve_path(args.checkpoint)
    model, tokenizer, meta = load_checkpoint(ckpt_path, device=device)
    run_name = meta.get("run_name", ckpt_path.parent.name)
    dtype = "bf16" if device.startswith("cuda") else "fp32"
    block_size = model.config.block_size

    data_dir = resolve_path(args.data_dir)
    results = {
        "run_name": run_name,
        "checkpoint": str(args.checkpoint).replace("\\", "/"),
        "checkpoint_step": int(meta.get("step", 0)),
        "checkpoint_val_loss": float(meta.get("val_loss", float("nan"))),
        "model_parameters": count_parameters(model),
        "model_config": model.config.to_dict(),
        "device": device,
        "dtype": dtype,
        "splits": {},
        "samples": [],
    }

    for split in args.splits:
        jsonl = data_dir / f"{split}.jsonl"
        if not jsonl.exists():
            print(f"[eval] skipping missing split: {jsonl}")
            continue
        ds = PackedChatDataset(jsonl, tokenizer, block_size=block_size)
        loader = DataLoader(ds, batch_size=16, shuffle=False, drop_last=False)
        t0 = time.perf_counter()
        loss, ppl, scored_tokens = evaluate_loss(model, loader, device, dtype)
        elapsed = time.perf_counter() - t0
        results["splits"][split] = {
            "loss": round(loss, 6),
            "perplexity": round(ppl, 4),
            "scored_tokens": scored_tokens,
            "examples": ds.stats["examples"],
            "blocks": ds.num_blocks,
            "eval_seconds": round(elapsed, 2),
        }
        print(f"[eval] {split}: loss={loss:.4f} | ppl={ppl:.2f} | scored_tokens={scored_tokens}")

    if args.samples > 0:
        sample_examples = None
        for split_name in ["test", *args.splits, "val", "train"]:
            candidate = data_dir / f"{split_name}.jsonl"
            if candidate.exists():
                sample_examples = load_jsonl(candidate)
                break
        if sample_examples is None:
            raise FileNotFoundError(f"No sample source JSONL found in {data_dir}")
        chosen = sample_examples[args.sample_offset : args.sample_offset + args.samples]
        for ex in chosen:
            t0 = time.perf_counter()
            generated = generate_answer(
                model,
                tokenizer,
                ex["prompt"],
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                seed=args.seed,
                device=device,
            )
            gen_seconds = time.perf_counter() - t0
            results["samples"].append(
                {
                    "id": ex["id"],
                    "group": ex.get("group"),
                    "prompt": ex["prompt"],
                    "generated": generated,
                    "generated_chars": len(generated),
                    "generation_seconds": round(gen_seconds, 2),
                }
            )
            print(f"[sample] {ex['prompt']}\n---\n{generated[:300]}...\n")

    results["sample_settings"] = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "seed": args.seed,
    }
    out_path = resolve_path(args.out) if args.out else resolve_path(f"reports/eval_{run_name}.json")
    write_json(out_path, results)
    print(f"[eval] saved {out_path}")


if __name__ == "__main__":
    main()
