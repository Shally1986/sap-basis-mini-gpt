from __future__ import annotations

from basisllm.prompts import END_ID, END_TOKEN, SPECIAL_TOKENS, USER_ID, build_prompt
from basisllm.tokenizer import ByteBPETokenizer, train_bpe


def tiny_texts() -> list[str]:
    return [
        "SAP HANA troubleshooting guide: check the system log in SM21 and short dumps in ST22.",
        "Background job cancelled: inspect the job log in SM37 and the system log SM21.",
        "RFC connection failed: test the destination in SM59 and review the gateway trace.",
        "SAP Basis administration notes: work processes, dispatcher, memory, locks, transports.",
        "The quick brown fox jumps over the lazy dog. SAP Basis troubleshooting 101.",
        "HANA memory usage is high; check alerts, expensive statements and trace files.",
    ] * 5


def test_bpe_training_roundtrip_and_special_tokens(tmp_path):
    data = train_bpe(tiny_texts(), vocab_size=320)
    tok = ByteBPETokenizer(data["vocab"], data["merges"], data["special_tokens"])
    assert tok.vocab_size <= 320
    assert tok.vocab_size > 261

    samples = [
        "SAP HANA troubleshooting guide: check SM21 and ST22.",
        "Umlauts: Überblick, größe, café — and symbols: → ✓",
        "Tabs\tand newlines\nand  multiple   spaces.",
        "def f(x):\n    return x ** 2  # code-like text",
    ]
    for text in samples:
        ids = tok.encode(text)
        assert tok.decode(ids) == text
        assert all(isinstance(i, int) for i in ids)

    # Special tokens are atomic and are skipped by default during decoding.
    prompt = build_prompt("How do I check work processes?")
    ids = tok.encode(prompt)
    assert ids[0] == tok.vocab["<|system|>"]
    assert USER_ID in ids
    assert ids[-1] == tok.vocab["<|assistant|>"]
    assert tok.decode(ids, skip_special=True) == tok.decode(ids, skip_special=False).replace(
        "<|system|>", ""
    ).replace("<|user|>", "").replace("<|assistant|>", "").replace("<|end|>", "").replace("<|pad|>", "")

    roundtrip = tok.decode(ids, skip_special=False)
    assert "<|system|>" in roundtrip and "<|assistant|>" in roundtrip and END_TOKEN in roundtrip

    # Unknown-special-looking text is still encoded as ordinary bytes when specials are disabled.
    plain = tok.encode("literal <|user|> marker", allow_special=False)
    assert USER_ID not in plain
    assert tok.decode(plain) == "literal <|user|> marker"


def test_bpe_save_load_and_compression(tmp_path):
    data = train_bpe(tiny_texts(), vocab_size=320)
    tok = ByteBPETokenizer(data["vocab"], data["merges"], data["special_tokens"])
    path = tmp_path / "tokenizer.json"
    tok.save(path)
    loaded = ByteBPETokenizer.from_file(path)
    text = tiny_texts()[0]
    ids = loaded.encode(text)
    assert loaded.decode(ids) == text
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.merges == tok.merges
    assert len(text) / len(ids) > 1.5
    assert loaded.pad_id == 0
    assert loaded.end_id == END_ID
    assert len(SPECIAL_TOKENS) == 5


def test_empty_and_small_vocab_errors():
    try:
        train_bpe(["hello"], vocab_size=10)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for vocab smaller than specials + bytes")
    tok = ByteBPETokenizer({"<|pad|>": 0}, [], special_tokens=["<|pad|>"])
    assert tok.encode("") == []
    assert tok.decode([]) == ""
