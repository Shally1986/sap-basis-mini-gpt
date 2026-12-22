from __future__ import annotations

import json

import pytest

from basisllm.data import PackedChatDataset
from basisllm.data_prep import (
    _split_groups,
    build_question,
    clean_content,
    display_title,
    find_pii,
    group_key,
)
from basisllm.prompts import SPECIAL_TOKENS
from basisllm.tokenizer import BYTE_ENCODER, ByteBPETokenizer


def manual_tokenizer() -> ByteBPETokenizer:
    vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    for b in range(256):
        vocab[BYTE_ENCODER[b]] = len(vocab)
    return ByteBPETokenizer(vocab, [], SPECIAL_TOKENS)


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def test_packed_chat_dataset_shapes_and_masks(tmp_path):
    tok = manual_tokenizer()
    rows = [
        {"id": f"x{i}", "prompt": f"Question {i} about SM21?", "response": f"Answer {i}: check the system log."}
        for i in range(6)
    ]
    path = tmp_path / "toy.jsonl"
    write_jsonl(path, rows)
    ds = PackedChatDataset(path, tok, block_size=64)
    assert len(ds) == ds.num_blocks
    assert ds.num_blocks >= 1
    assert ds.stats["examples"] == 6
    assert ds.stats["raw_tokens"] == ds.stats["prompt_tokens"] + ds.stats["assistant_tokens"]
    assert 0 < ds.stats["assistant_token_fraction"] < 1
    assert ds.stats["blocks_with_loss"] >= 1

    x, y, mask = ds[0]
    assert x.shape == y.shape == mask.shape == (64,)
    assert mask.dtype == torch_bool()
    assert torch_equal(y[:-1], x[1:])
    # Every assistant token (except none, because the first token is a system token) is scored.
    total_scored = sum(int(ds[i][2].sum()) for i in range(len(ds)))
    assert total_scored == ds.stats["assistant_tokens"]

    # Labels are shifted by one relative to the flat token stream.
    assert int(x[0]) == tok.vocab["<|system|>"]


def torch_bool():
    import torch

    return torch.bool


def torch_equal(a, b):
    import torch

    return bool(torch.equal(a, b))


def test_packed_dataset_empty_raises(tmp_path):
    tok = manual_tokenizer()
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        PackedChatDataset(path, tok, block_size=16)


def test_data_cleaning_helpers():
    assert display_title("## 3.1.5.4 Memory Leaks") == "Memory Leaks"
    assert display_title("## 2.2.1  SQL Error Reference") == "SQL Error Reference"
    assert group_key("## 3.1.5.4 Memory Leaks") == "3.1.5"
    assert group_key("## 2.2.1 SQL Error Reference") == "2.2.1"
    assert group_key("## 7 SQLHANA SQLDBC Error Codes") == "7"
    assert group_key("Appendix and Glossary") == "misc"

    content = "## 3.1.5.4 Memory Leaks\n\nA memory leak grows over time.\n\n\n\nCheck trace files."
    cleaned = clean_content(content, "## 3.1.5.4 Memory Leaks")
    assert cleaned.startswith("A memory leak")
    assert "\n\n\n" not in cleaned
    assert "check trace files" in cleaned.lower()

    q1 = build_question("Memory Leaks", 0)
    q2 = build_question("Memory Leaks", 1)
    assert "Memory Leaks" in q1 and "Memory Leaks" in q2
    assert q1 != q2
    assert build_question("What is a lock?", 0) == "What is a lock?"

    assert find_pii("Contact us at basis.team@example.com for help") == ["email"]
    assert find_pii("Call +91 98765 43210 for escalation") == ["phone"]
    assert find_pii("See SAP Note 2000003 and transaction SM21 for details.") == []
    assert find_pii("In 2024 the system had 1234567 rows.") == []


def test_group_aware_split_keeps_chapters_together():
    rows = []
    for ch in range(1, 11):
        for i in range(5):
            rows.append({"id": f"{ch}_{i}", "group": f"3.1.{ch}", "source_index": i})
    splits = _split_groups(rows, seed=42)
    assert sum(len(v) for v in splits.values()) == len(rows)
    assert len(splits["train"]) > 0 and len(splits["val"]) > 0 and len(splits["test"]) > 0
    seen = {}
    for name, items in splits.items():
        for item in items:
            assert item["group"] not in seen or seen[item["group"]] == name
            seen[item["group"]] = name
    # Same input -> same split.
    again = _split_groups(rows, seed=42)
    assert {k: [r["id"] for r in v] for k, v in splits.items()} == {k: [r["id"] for r in v] for k, v in again.items()}
