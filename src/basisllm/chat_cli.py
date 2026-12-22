"""Interactive / single-shot chat harness for the clean public BasisMini model.

The default checkpoint (``models/clean_mini/best.pt``) is included in this repository and was
trained ONLY on the MIT synthetic Q&A derived from the curated cards. It is a small research
model: treat answers as unverified, not as production SAP advice.

Usage:
    python -m basisllm.chat_cli --question "My SM37 job was cancelled. What should I check?"
    python -m basisllm.chat_cli                 # interactive loop; type 'exit' to quit
"""

from __future__ import annotations

import argparse

from .generate import generate_answer, load_checkpoint
from .model import count_parameters
from .utils import pick_device, resolve_path, set_seed

EXAMPLES = [
    "My background job was cancelled in SM37. What should I check first?",
    "SM59 RFC connection test fails after a password change",
    "Transport import in STMS fails with return code 8",
    "SU53 shows a missing authorization object",
    "HANA memory usage is at 90% and alerts are firing",
    "How do I analyze expensive SQL statements in SAP HANA?",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the clean public BasisMini tiny model.")
    parser.add_argument("--checkpoint", default="models/clean_mini/best.pt")
    parser.add_argument("--question", "-q", default=None, help="Single question; omit for interactive mode")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--temperature", type=float, default=0.3, help="Recommended 0.2–0.4 for this tiny model")
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = pick_device(args.device)
    ckpt = resolve_path(args.checkpoint)
    model, tokenizer, meta = load_checkpoint(ckpt, device=device)
    print("BasisMini clean chat harness")
    print(f"  checkpoint : {ckpt}")
    print(
        f"  model      : {count_parameters(model) / 1e6:.2f}M params · context {model.config.block_size} "
        f"· vocab {tokenizer.vocab_size} · step {meta.get('step', '?')} · val loss {meta.get('val_loss', float('nan')):.4f}"
    )
    print(f"  device     : {device}")
    print("  PROOF OF CONCEPT ONLY — trained on MIT synthetic Q&A from 26 curated cards; not production SAP advice.\n")

    def reply(question: str) -> str:
        return generate_answer(
            model,
            tokenizer,
            question,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed,
            device=device,
        )

    if args.question:
        print(f"You: {args.question}\n")
        print(reply(args.question))
        return

    print("Enter a question (single-turn). Type 'examples' for sample prompts or 'exit' to quit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", ":q"}:
            break
        if question.lower() == "examples":
            for ex in EXAMPLES:
                print(f"  - {ex}")
            print()
            continue
        print("\nBasisMini (unverified):\n" + reply(question) + "\n")


if __name__ == "__main__":
    main()
