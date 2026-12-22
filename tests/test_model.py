from __future__ import annotations

import torch

from basisllm.generate import generate_answer
from basisllm.model import GPT, GPTConfig, count_parameters
from basisllm.prompts import SPECIAL_TOKENS, build_prompt
from basisllm.tokenizer import BYTE_ENCODER, ByteBPETokenizer


def tiny_config() -> GPTConfig:
    return GPTConfig(
        vocab_size=64,
        block_size=16,
        n_layer=2,
        n_head=2,
        n_embd=16,
        mlp_hidden=32,
        dropout=0.0,
        bias=False,
        tie_weights=True,
    )


def manual_tokenizer() -> ByteBPETokenizer:
    vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    for b in range(256):
        vocab[BYTE_ENCODER[b]] = len(vocab)
    return ByteBPETokenizer(vocab, [], SPECIAL_TOKENS)


def test_forward_loss_shapes_and_tied_weights():
    torch.manual_seed(0)
    cfg = tiny_config()
    model = GPT(cfg)
    assert count_parameters(model) > 0
    assert model.lm_head.weight is model.tok_emb.weight
    x = torch.randint(0, cfg.vocab_size, (2, 8))
    y = torch.randint(0, cfg.vocab_size, (2, 8))
    mask = torch.zeros(2, 8, dtype=torch.bool)
    mask[:, 4:] = True
    logits, loss, present = model(x, targets=y, loss_mask=mask)
    assert logits.shape == (2, 8, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    assert present is None

    _, loss_all, _ = model(x, targets=y)
    assert loss_all is not None and torch.isfinite(loss_all)

    # All-masked batches must still produce a differentiable zero loss.
    empty_mask = torch.zeros(2, 8, dtype=torch.bool)
    _, zero_loss, _ = model(x, targets=y, loss_mask=empty_mask)
    assert zero_loss is not None and float(zero_loss.detach()) == 0.0
    zero_loss.backward()


def test_causality():
    torch.manual_seed(1)
    model = GPT(tiny_config()).eval()
    x = torch.randint(0, 64, (1, 10))
    x2 = x.clone()
    x2[0, 6] = (x2[0, 6] + 1) % 64
    with torch.no_grad():
        logits1, _, _ = model(x)
        logits2, _, _ = model(x2)
    assert torch.allclose(logits1[:, :6], logits2[:, :6], atol=1e-6)
    assert not torch.allclose(logits1[:, 6], logits2[:, 6], atol=1e-6)


def test_kv_cache_matches_full_forward():
    torch.manual_seed(2)
    cfg = GPTConfig(
        vocab_size=64, block_size=24, n_layer=2, n_head=2, n_embd=16, mlp_hidden=32, dropout=0.0
    )
    model = GPT(cfg).eval()
    x = torch.randint(0, 64, (1, 12))
    with torch.no_grad():
        full_logits, _, _ = model(x)
        prefill_logits, _, past = model(x[:, :7], use_cache=True)
        assert torch.allclose(full_logits[:, :7], prefill_logits, atol=1e-5)
        step_logits, _, past2 = model(x[:, 7:8], past_kv=past, use_cache=True)
        assert torch.allclose(full_logits[:, 7:8], step_logits, atol=1e-5)
        # Feeding a multi-token chunk with an offset causal mask must also match.
        chunk_logits, _, _ = model(x[:, 8:12], past_kv=past2, use_cache=True)
        assert torch.allclose(full_logits[:, 8:12], chunk_logits, atol=1e-5)


def test_generation_cached_equals_uncached():
    torch.manual_seed(3)
    tok = manual_tokenizer()
    cfg = GPTConfig(
        vocab_size=tok.vocab_size, block_size=64, n_layer=1, n_head=2, n_embd=16, mlp_hidden=32, dropout=0.0
    )
    model = GPT(cfg).eval()
    prompt = "How do I check SM21?"
    assert build_prompt(prompt).endswith("<|assistant|>")
    out_cached = generate_answer(
        model, tok, prompt, max_new_tokens=8, temperature=0.0, top_k=0, top_p=1.0, seed=7, use_cache=True
    )
    out_plain = generate_answer(
        model, tok, prompt, max_new_tokens=8, temperature=0.0, top_k=0, top_p=1.0, seed=7, use_cache=False
    )
    assert out_cached == out_plain
    assert "<|" not in out_cached
