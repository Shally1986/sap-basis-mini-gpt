"""Sampling and checkpoint loading for the from-scratch GPT."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from .model import GPT, GPTConfig
from .prompts import ASSISTANT_ID, END_ID, PAD_ID, SYSTEM_ID, USER_ID, build_prompt
from .tokenizer import ByteBPETokenizer

DISALLOWED_GENERATION_IDS = (PAD_ID, SYSTEM_ID, USER_ID, ASSISTANT_ID)


def sample_from_logits(
    logits: torch.Tensor,
    temperature: float = 0.8,
    top_k: int = 0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample one token ID from a 1-D logits vector."""
    logits = logits.float()
    if temperature <= 0:
        return torch.argmax(logits).view(1)
    logits = logits / temperature
    if top_k > 0:
        k = min(int(top_k), logits.numel())
        kth = torch.topk(logits, k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    if top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove = cumulative - sorted_probs > top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum().clamp_min(1e-12)
        probs = torch.zeros_like(probs).scatter(0, sorted_idx, sorted_probs)
    return torch.multinomial(probs, num_samples=1, generator=generator)


@torch.no_grad()
def generate_answer(
    model: GPT,
    tokenizer: ByteBPETokenizer,
    question: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.0,
    seed: int = 42,
    device: torch.device | str | None = None,
    use_cache: bool = True,
) -> str:
    """Generate a single-turn answer for ``question`` using the canonical chat template."""
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    model.eval()
    block_size = model.config.block_size

    prompt_text = build_prompt(question)
    prompt_ids = tokenizer.encode(prompt_text)
    max_prompt = block_size - 1
    if len(prompt_ids) > max_prompt:
        prompt_ids = prompt_ids[-max_prompt:]
    room = block_size - len(prompt_ids)
    max_new_tokens = max(1, min(int(max_new_tokens), room))

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated: list[int] = []
    past_kv = None

    for _ in range(max_new_tokens):
        if use_cache:
            idx = input_ids if past_kv is None else input_ids[:, -1:]
            logits, _, past_kv = model(idx, past_kv=past_kv, use_cache=True)
        else:
            idx = input_ids[:, -block_size:]
            logits, _, _ = model(idx, use_cache=False)
        next_logits = logits[0, -1, :].float()

        if repetition_penalty and repetition_penalty != 1.0:
            seen = set(input_ids[0].tolist()) | set(generated)
            seen.discard(END_ID)
            seen_list = sorted(seen)
            if seen_list:
                idx_t = torch.tensor(seen_list, dtype=torch.long, device=next_logits.device)
                vals = next_logits[idx_t]
                next_logits[idx_t] = torch.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)

        for special_id in DISALLOWED_GENERATION_IDS:
            next_logits[special_id] = float("-inf")

        next_id = int(sample_from_logits(next_logits, temperature, top_k, top_p, generator=gen).item())
        if next_id == END_ID:
            break
        generated.append(next_id)
        input_ids = torch.cat([input_ids, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1)

    return tokenizer.decode(generated, skip_special=True).strip()


def load_checkpoint(checkpoint_path: str | Path, device: str | torch.device = "cpu") -> tuple[GPT, ByteBPETokenizer, dict]:
    """Load ``best.pt`` / ``latest.pt`` plus its self-contained tokenizer and metadata."""
    checkpoint_path = Path(checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = GPTConfig.from_dict(ckpt["model_config"])
    model = GPT(config)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    tokenizer_path = checkpoint_path.parent / "tokenizer.json"
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer not found next to checkpoint: {tokenizer_path}")
    tokenizer = ByteBPETokenizer.from_file(tokenizer_path)
    meta = {k: v for k, v in ckpt.items() if k not in {"model", "model_config"}}
    return model, tokenizer, meta
