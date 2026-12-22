from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch

from basisllm.generate import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "clean_mini"
GGUF_PATH = MODEL_DIR / "basis-mini-clean-mini-f16.gguf"
GGUF_SHA256 = "990398f87d8fa4ecfc73ab8430f0f6fe4c810d7e1487ababa354388964c5c04c"
GGUF_BYTES = 10_763_392


def field_value(reader: gguf.GGUFReader, key: str):
    field = reader.get_field(key)
    assert field is not None, f"missing GGUF metadata key {key}"
    return field.contents()


def read_gguf_string(reader: gguf.GGUFReader, key: str) -> str:
    field = reader.get_field(key)
    assert field is not None, f"missing GGUF metadata key {key}"
    return bytes(field.parts[-1]).decode("utf-8")


def test_committed_gguf_metadata_and_tokenizer():
    assert GGUF_PATH.exists()
    raw = GGUF_PATH.read_bytes()
    assert len(raw) == GGUF_BYTES
    assert hashlib.sha256(raw).hexdigest() == GGUF_SHA256

    reader = gguf.GGUFReader(GGUF_PATH)
    assert read_gguf_string(reader, "general.architecture") == "llama"
    assert field_value(reader, "general.file_type") == int(gguf.LlamaFileType.MOSTLY_F16)
    expected_ints = {
        "llama.block_count": 6,
        "llama.context_length": 1024,
        "llama.embedding_length": 256,
        "llama.feed_forward_length": 704,
        "llama.attention.head_count": 4,
        "llama.attention.head_count_kv": 4,
        "llama.attention.key_length": 64,
        "llama.attention.value_length": 64,
        "llama.rope.dimension_count": 64,
        "llama.vocab_size": 2048,
        "tokenizer.ggml.bos_token_id": 1,
        "tokenizer.ggml.eos_token_id": 4,
        "tokenizer.ggml.padding_token_id": 0,
        "tokenizer.ggml.unknown_token_id": 0,
    }
    for key, expected in expected_ints.items():
        assert field_value(reader, key) == expected, key
    assert field_value(reader, "llama.rope.freq_base") == pytest.approx(10000.0)
    assert field_value(reader, "llama.attention.layer_norm_rms_epsilon") == pytest.approx(1e-6)
    assert field_value(reader, "tokenizer.ggml.add_bos_token") is False
    assert field_value(reader, "tokenizer.ggml.add_eos_token") is False

    assert read_gguf_string(reader, "tokenizer.ggml.model") == "gpt2"
    assert read_gguf_string(reader, "tokenizer.ggml.pre") == "gpt-2"
    tokens = reader.get_field("tokenizer.ggml.tokens").contents()
    assert len(tokens) == 2048
    assert tokens[:5] == ["<|pad|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]
    token_types = reader.get_field("tokenizer.ggml.token_type").contents()
    assert token_types[:5] == [int(gguf.TokenType.CONTROL)] * 5
    assert set(token_types[5:]) == {int(gguf.TokenType.NORMAL)}
    merges = reader.get_field("tokenizer.ggml.merges").contents()
    assert len(merges) == 1787
    assert "o r" in merges

    template = read_gguf_string(reader, "tokenizer.chat_template")
    for marker in ("<|system|>", "<|user|>", "<|assistant|>", "<|end|>"):
        assert marker in template
    assert "You are BasisMini" in template


def test_gguf_tensors_match_pytorch_checkpoint_without_rope_permutation():
    reader = gguf.GGUFReader(GGUF_PATH)
    tensors = {t.name: t for t in reader.tensors}
    assert len(tensors) == 56
    assert sum(t.n_elements for t in reader.tensors) == 5_344_512

    model, _, _ = load_checkpoint(MODEL_DIR / "best.pt", device="cpu")
    sd = model.state_dict()

    def assert_close(name: str, expected: torch.Tensor):
        assert name in tensors, f"missing tensor {name}"
        actual = tensors[name].data
        ref = expected.detach().cpu().numpy()
        assert actual.shape == ref.shape, (name, actual.shape, ref.shape)
        if tensors[name].tensor_type == gguf.GGMLQuantizationType.F16:
            assert actual.dtype == np.float16
            np.testing.assert_array_equal(actual, ref.astype(np.float16), err_msg=name)
        else:
            assert tensors[name].tensor_type == gguf.GGMLQuantizationType.F32
            np.testing.assert_array_equal(actual, ref, err_msg=name)

    assert_close("token_embd.weight", sd["tok_emb.weight"])
    assert_close("output_norm.weight", sd["ln_f.weight"])
    assert "output.weight" not in tensors  # tied embeddings: llama.cpp reuses token_embd.weight
    for i in range(model.config.n_layer):
        p, q = f"blocks.{i}", f"blk.{i}"
        assert_close(f"{q}.attn_norm.weight", sd[f"{p}.attn_norm.weight"])
        assert_close(f"{q}.attn_q.weight", sd[f"{p}.attn.q_proj.weight"])
        assert_close(f"{q}.attn_k.weight", sd[f"{p}.attn.k_proj.weight"])
        assert_close(f"{q}.attn_v.weight", sd[f"{p}.attn.v_proj.weight"])
        assert_close(f"{q}.attn_output.weight", sd[f"{p}.attn.out_proj.weight"])
        assert_close(f"{q}.ffn_norm.weight", sd[f"{p}.mlp_norm.weight"])
        assert_close(f"{q}.ffn_gate.weight", sd[f"{p}.mlp.gate_proj.weight"])
        assert_close(f"{q}.ffn_up.weight", sd[f"{p}.mlp.up_proj.weight"])
        assert_close(f"{q}.ffn_down.weight", sd[f"{p}.mlp.down_proj.weight"])


def test_gguf_export_is_reproducible(tmp_path):
    out = tmp_path / "repro-f16.gguf"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "export_gguf.py"), "--outtype", "f16", "--out", str(out)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-1000:]
    assert out.stat().st_size == GGUF_BYTES
    assert hashlib.sha256(out.read_bytes()).hexdigest() == GGUF_SHA256
