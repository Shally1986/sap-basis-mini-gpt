"""Dataset utilities: encode prompt/response JSONL into packed causal-LM blocks."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .prompts import build_prompt
from .tokenizer import ByteBPETokenizer


def load_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class PackedChatDataset(Dataset):
    """A dialogue corpus packed into fixed-length causal-LM blocks.

    Each example is encoded as::

        <|system|>...<|end|><|user|>...<|end|><|assistant|>answer<|end|>

    The loss mask is 1 only for assistant answer tokens and the final ``<|end|>`` token.
    Consecutive examples are concatenated and cut into blocks of ``block_size + 1``
    tokens, giving ``(x, y, mask)`` where ``y`` is ``x`` shifted by one position.
    """

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer: ByteBPETokenizer,
        block_size: int = 1024,
        max_examples: int | None = None,
    ):
        self.jsonl_path = Path(jsonl_path)
        self.block_size = int(block_size)
        examples = load_jsonl(self.jsonl_path)
        if max_examples is not None:
            examples = examples[:max_examples]
        if not examples:
            raise ValueError(f"No examples found in {self.jsonl_path}")

        flat_tokens: list[int] = []
        flat_mask: list[int] = []
        prompt_tokens = 0
        assistant_tokens = 0
        response_token_lengths: list[int] = []
        for ex in examples:
            prompt_ids = tokenizer.encode(build_prompt(ex["prompt"]))
            completion_text = ex["response"].rstrip() + "<|end|>"
            completion_ids = tokenizer.encode(completion_text)
            prompt_tokens += len(prompt_ids)
            assistant_tokens += len(completion_ids)
            response_token_lengths.append(len(completion_ids))
            flat_tokens.extend(prompt_ids)
            flat_mask.extend([0] * len(prompt_ids))
            flat_tokens.extend(completion_ids)
            flat_mask.extend([1] * len(completion_ids))

        raw_tokens = len(flat_tokens)
        n_blocks = max(1, (raw_tokens - 1 + self.block_size - 1) // self.block_size)
        target_len = n_blocks * self.block_size + 1
        # Pad with pad_id (mask 0); length ensures every block has block_size+1 tokens.
        pad_id = tokenizer.pad_id
        flat_tokens.extend([pad_id] * (target_len - len(flat_tokens)))
        flat_mask.extend([0] * (target_len - len(flat_mask)))

        self.tokens = torch.tensor(flat_tokens, dtype=torch.long)
        self.mask = torch.tensor(flat_mask, dtype=torch.bool)
        self.num_blocks = n_blocks

        block_mask_sums = [
            int(self.mask[i * self.block_size + 1 : (i + 1) * self.block_size + 1].sum().item())
            for i in range(n_blocks)
        ]
        self.blocks_with_loss = [i for i, s in enumerate(block_mask_sums) if s > 0]
        self.stats = {
            "split_file": self.jsonl_path.name,
            "examples": len(examples),
            "raw_tokens": raw_tokens,
            "prompt_tokens": prompt_tokens,
            "assistant_tokens": assistant_tokens,
            "num_blocks": n_blocks,
            "blocks_with_loss": len(self.blocks_with_loss),
            "block_size": self.block_size,
            "assistant_token_fraction": round(assistant_tokens / max(1, raw_tokens), 4),
            "response_tokens_mean": round(sum(response_token_lengths) / len(response_token_lengths), 1),
            "response_tokens_max": int(max(response_token_lengths)),
            "response_tokens_p95": int(
                sorted(response_token_lengths)[min(len(response_token_lengths) - 1, int(0.95 * len(response_token_lengths)))]
            ),
        }

    def __len__(self) -> int:
        return self.num_blocks

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        start = idx * self.block_size
        end = start + self.block_size
        x = self.tokens[start:end]
        y = self.tokens[start + 1 : end + 1]
        mask = self.mask[start + 1 : end + 1]
        return x, y, mask
