"""Export the clean public BasisMini checkpoint to a llama.cpp-compatible GGUF.

The from-scratch GPT uses the same decoder block layout as llama.cpp's ``llama``
architecture: RMSNorm, adjacent-pair (GGML "normal") RoPE, SwiGLU and tied
embeddings. No Q/K weight permutation is needed because the model already uses
consecutive-pair RoPE rather than the split-half layout used by Hugging Face
Llama checkpoints.

Usage:
    python scripts/export_gguf.py                     # F16 GGUF in models/clean_mini/
    python scripts/export_gguf.py --outtype f32       # F32 GGUF (for logit checks)
    python scripts/export_gguf.py --out path.gguf --outtype f16
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from basisllm.generate import load_checkpoint  # noqa: E402
from basisllm.model import GPT, GPTConfig  # noqa: E402
from basisllm.prompts import END_ID, PAD_ID, SYSTEM_ID, SYSTEM_PROMPT  # noqa: E402
from basisllm.tokenizer import ByteBPETokenizer  # noqa: E402

DEFAULT_CHECKPOINT = ROOT / "models" / "clean_mini" / "best.pt"
DEFAULT_OUTPUTS = {
    "f16": ROOT / "models" / "clean_mini" / "basis-mini-clean-mini-f16.gguf",
    "f32": ROOT / "models" / "clean_mini" / "basis-mini-clean-mini-f32.gguf",
}

# llama.cpp Jinja template matching the exact training format:
#   <|system|>SYSTEM_PROMPT<|end|><|user|>QUESTION<|end|><|assistant|>ANSWER<|end|>
# If the caller does not supply a system message, the canonical training system
# prompt is inserted so user-only chat invocations stay in distribution.
CHAT_TEMPLATE_TEMPLATE = (
    "{%- if not (messages and messages[0]['role'] == 'system') -%}"
    "<|system|>" + SYSTEM_PROMPT + "<|end|>"
    "{%- endif -%}"
    "{%- for message in messages -%}"
    "{%- if message['role'] == 'system' -%}<|system|>{{ message['content'] }}<|end|>"
    "{%- elif message['role'] == 'user' -%}<|user|>{{ message['content'] }}<|end|>"
    "{%- elif message['role'] == 'assistant' -%}<|assistant|>{{ message['content'] }}<|end|>"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}<|assistant|>{%- endif -%}"
)

ROPE_FREQ_BASE = 10000.0
RMS_NORM_EPS = 1e-6


def validate_architecture(config: GPTConfig) -> None:
    """Fail loudly if the checkpoint cannot map to llama.cpp's llama graph."""
    if config.bias:
        raise ValueError("GGUF export supports bias=False only")
    if not config.tie_weights:
        raise ValueError("GGUF export expects tie_weights=True (untied export is not implemented)")
    if config.n_embd % config.n_head != 0:
        raise ValueError("n_embd must be divisible by n_head")
    head_dim = config.n_embd // config.n_head
    if head_dim % 2 != 0:
        raise ValueError("head_dim must be even for RoPE")
    if config.mlp_hidden is None:
        raise ValueError("mlp_hidden must be set")
    if config.n_layer < 1 or config.block_size < 1:
        raise ValueError("invalid model dimensions")


def state_dict_to_gguf_tensors(model: GPT) -> dict[str, np.ndarray]:
    """Map PyTorch parameter names to llama.cpp GGUF tensor names (no RoPE permute)."""
    config = model.config
    sd = model.state_dict()
    out: dict[str, np.ndarray] = {}

    embeddings = sd["tok_emb.weight"].detach().cpu().float().numpy()
    out["token_embd.weight"] = embeddings
    out["output_norm.weight"] = sd["ln_f.weight"].detach().cpu().float().numpy()

    for i in range(config.n_layer):
        p = f"blocks.{i}"
        q = f"blk.{i}"
        out[f"{q}.attn_norm.weight"] = sd[f"{p}.attn_norm.weight"].detach().cpu().float().numpy()
        # Our apply_rope pairs adjacent channels (0,1), (2,3), ... which is GGML's
        # NORMAL RoPE for LLM_ARCH_LLAMA, so Q/K rows must not be permuted.
        out[f"{q}.attn_q.weight"] = sd[f"{p}.attn.q_proj.weight"].detach().cpu().float().numpy()
        out[f"{q}.attn_k.weight"] = sd[f"{p}.attn.k_proj.weight"].detach().cpu().float().numpy()
        out[f"{q}.attn_v.weight"] = sd[f"{p}.attn.v_proj.weight"].detach().cpu().float().numpy()
        out[f"{q}.attn_output.weight"] = sd[f"{p}.attn.out_proj.weight"].detach().cpu().float().numpy()
        out[f"{q}.ffn_norm.weight"] = sd[f"{p}.mlp_norm.weight"].detach().cpu().float().numpy()
        out[f"{q}.ffn_gate.weight"] = sd[f"{p}.mlp.gate_proj.weight"].detach().cpu().float().numpy()
        out[f"{q}.ffn_up.weight"] = sd[f"{p}.mlp.up_proj.weight"].detach().cpu().float().numpy()
        out[f"{q}.ffn_down.weight"] = sd[f"{p}.mlp.down_proj.weight"].detach().cpu().float().numpy()

    # Tied lm_head is omitted: llama.cpp duplicates token_embd.weight as output.weight.
    assert torch.equal(sd["lm_head.weight"], sd["tok_emb.weight"])
    return out


def tokenizer_gguf_fields(tokenizer: ByteBPETokenizer) -> dict:
    """Build the GGUF tokenizer metadata for the byte-level BPE tokenizer."""
    if tokenizer.vocab_size != len(tokenizer.id_to_token):
        raise ValueError("vocab IDs must be contiguous 0..vocab_size-1")
    tokens: list[str] = []
    token_types: list[int] = []
    import gguf

    special = set(tokenizer.special_tokens)
    for i in range(tokenizer.vocab_size):
        tok = tokenizer.id_to_token.get(i)
        if tok is None:
            raise ValueError(f"missing token id {i}")
        tokens.append(tok)
        token_types.append(gguf.TokenType.CONTROL if tok in special else gguf.TokenType.NORMAL)
    merges = []
    for a, b in tokenizer.merges:
        if " " in a or " " in b:
            raise ValueError("space found inside merge token; byte-level encoding should prevent this")
        merges.append(f"{a} {b}")
    return {
        "tokens": tokens,
        "token_types": token_types,
        "merges": merges,
        "bos_id": SYSTEM_ID,
        "eos_id": END_ID,
        "pad_id": PAD_ID,
        # Byte-level BPE has no unknown token; point UNK at PAD like llama.cpp's default.
        "unk_id": PAD_ID,
    }


def export_gguf(
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    out: str | Path | None = None,
    outtype: str = "f16",
    model_name: str = "BasisMini Clean Mini Chat",
) -> Path:
    import gguf

    if outtype not in {"f16", "f32"}:
        raise ValueError("outtype must be f16 or f32")
    out_path = Path(out) if out is not None else DEFAULT_OUTPUTS[outtype]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(checkpoint)
    model, tokenizer, meta = load_checkpoint(checkpoint, device="cpu")
    config = model.config
    validate_architecture(config)

    head_dim = config.n_embd // config.n_head
    file_type = gguf.LlamaFileType.MOSTLY_F16 if outtype == "f16" else gguf.LlamaFileType.ALL_F32

    writer = gguf.GGUFWriter(out_path, arch="llama")
    # GGUFWriter's constructor already writes general.architecture.
    writer.add_type(gguf.GGUFType.MODEL)
    writer.add_name(model_name)
    writer.add_description(
        "BasisMini clean mini chat model (5.34M) trained only on MIT synthetic Q&A from 26 curated SAP Basis cards. "
        "Proof of concept only; not production SAP advice."
    )
    writer.add_author("Shally1986")
    writer.add_license("mit")
    writer.add_file_type(file_type)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    writer.add_block_count(config.n_layer)
    writer.add_context_length(config.block_size)
    writer.add_embedding_length(config.n_embd)
    writer.add_feed_forward_length(int(config.mlp_hidden))
    writer.add_head_count(config.n_head)
    writer.add_head_count_kv(config.n_head)
    writer.add_key_length(head_dim)
    writer.add_value_length(head_dim)
    writer.add_rope_dimension_count(head_dim)
    writer.add_rope_freq_base(ROPE_FREQ_BASE)
    writer.add_layer_norm_rms_eps(RMS_NORM_EPS)
    writer.add_vocab_size(tokenizer.vocab_size)

    tok_fields = tokenizer_gguf_fields(tokenizer)
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("gpt-2")
    writer.add_token_list(tok_fields["tokens"])
    writer.add_token_types(tok_fields["token_types"])
    writer.add_token_merges(tok_fields["merges"])
    writer.add_bos_token_id(tok_fields["bos_id"])
    writer.add_eos_token_id(tok_fields["eos_id"])
    writer.add_pad_token_id(tok_fields["pad_id"])
    writer.add_unk_token_id(tok_fields["unk_id"])
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)
    writer.add_chat_template(CHAT_TEMPLATE_TEMPLATE)

    tensors = state_dict_to_gguf_tensors(model)
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr)
        if outtype == "f16" and arr.ndim == 2:
            arr = np.ascontiguousarray(arr.astype(np.float16))
        writer.add_tensor(name, arr)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size = out_path.stat().st_size
    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"[gguf] checkpoint: {checkpoint}")
    print(f"[gguf] model: {config.n_layer}L x {config.n_embd}d, {config.n_head} heads x {head_dim}, "
          f"ffn {config.mlp_hidden}, vocab {tokenizer.vocab_size}, ctx {config.block_size}, step {meta.get('step', '?')}")
    print(f"[gguf] tokens: {len(tok_fields['tokens'])}, merges: {len(tok_fields['merges'])}")
    print(f"[gguf] tensors: {len(tensors)} ({'F16 matrices + F32 norms' if outtype == 'f16' else 'all F32'})")
    print(f"[gguf] wrote {out_path} ({size:,} bytes) sha256={digest}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export BasisMini clean checkpoint to GGUF (llama.cpp llama arch).")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--out", default=None)
    parser.add_argument("--outtype", choices=["f16", "f32"], default="f16")
    parser.add_argument("--name", default="BasisMini Clean Mini Chat")
    args = parser.parse_args()
    export_gguf(args.checkpoint, args.out, args.outtype, args.name)


if __name__ == "__main__":
    main()
