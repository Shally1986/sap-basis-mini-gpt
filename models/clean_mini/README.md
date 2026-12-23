# BasisMini Clean Mini Chat — public-safe 5.34M model

This directory contains a **clean, downloadable from-scratch tiny chat model** that can be used in a harness for chatting.

| File | Size | Notes |
|---|---:|---|
| `best.pt` | 23,493,304 bytes | self-contained PyTorch checkpoint: model weights + model/training config + metadata |
| `tokenizer.json` | 58,901 bytes | byte-level BPE tokenizer trained from scratch on the clean synthetic training text |
| `basis-mini-clean-mini-f16.gguf` | 10,763,392 bytes | llama.cpp-compatible GGUF (`llama` architecture, F16 matrices + F32 norms, embedded chat template) |
| `README.md` | — | this model card |

- **SHA-256 of `best.pt`:** `cec71ebbdda5c31fe1c54740f7fca06d263b4cf3a8dab0e07139ed090fe6b413`
- **SHA-256 of `basis-mini-clean-mini-f16.gguf`:** `990398f87d8fa4ecfc73ab8430f0f6fe4c810d7e1487ababa354388964c5c04c`
- **Licence:** MIT (model weights, tokenizer, synthetic data and code).
- **Public-safe:** **No Hugging Face dataset text and no v2 dataset-derived weights were used.** Training data is solely the 2,000 MIT synthetic Q&A pairs in `knowledge/synthetic/`, which are derived only from the 26 curated cards in `knowledge/basis_kb.yaml`.

## Model

| Property | Value |
|---|---|
| Architecture | decoder-only GPT implemented from scratch (RoPE, RMSNorm, SwiGLU, causal SDPA, tied embeddings, KV-cache sampling) |
| Parameters | 5,344,512 (5.34M) |
| Layers / d_model / heads / MLP hidden | 6 / 256 / 4 / 704 |
| Context / vocab | 1,024 / 2,048 (1,787 BPE merges + 256 bytes + 5 specials) |
| Dropout | 0.1 |
| Training data | all 2,000 synthetic Q&A pairs from the 26 curated cards; stratified split 1,792 train / 208 val |
| Tokenizer training text | 2,033,852 characters (clean synthetic train text only) |
| Train tokens / blocks | 635,677 raw tokens → 621 packed blocks; 439,875 scored assistant tokens |
| Optimiser | AdamW (β 0.9/0.95), weight decay 0.1, peak LR 1e-3, 40 warmup + cosine, grad clip 1.0, bf16 |
| Batch / steps | 8 blocks × 1,024 tokens · 1,092 planned, best at step 570, early stop |
| Training time / hardware | 75.4 s on an 8 GB NVIDIA GPU · peak VRAM 975.9 MB |
| Val loss / ppl | **0.7563 / 2.13** (208 held-out synthetic paraphrases, same 26 cards — in-distribution, not unseen-card generalisation) |
| Training script | `scripts/train_clean_chat.py` |
| Training report | `reports/training_clean_mini.json` |
| Eval report | `reports/eval_clean_mini.json` |

## How to chat with it (harness)

The harness is `python -m basisllm.chat_cli`. It uses only local code + the checkpoint/tokenizer in this directory.

```powershell
# from the repository root, after installing the package (uv pip install -e ".[dev]" or pip install -e .)
.venv\Scripts\python.exe -m basisllm.chat_cli --question "My background job was cancelled in SM37. What should I check first?"
.venv\Scripts\python.exe -m basisllm.chat_cli
```

Interactive mode is single-turn: type a question, read the answer, type `examples` for sample prompts, or `exit` to quit. Defaults: temperature **0.3**, top-p 0.9, top-k 40, max 220 new tokens, seed 42. **Use temperature ~0.2–0.4**; at 0.6+ this tiny model can drift to a neighbouring card topic.

Options: `--checkpoint models/clean_mini/best.pt` (default), `--device auto|cuda|cpu`, `--temperature`, `--top-p`, `--top-k`, `--max-new-tokens`, `--seed`.

### Python API snippet

```python
from basisllm.generate import load_checkpoint, generate_answer

model, tokenizer, meta = load_checkpoint("models/clean_mini/best.pt", device="cuda")
answer = generate_answer(
    model, tokenizer,
    "SM59 RFC connection test fails after a password change",
    max_new_tokens=220, temperature=0.3, top_p=0.9, top_k=40, seed=42, device="cuda",
)
print(answer)
```

### Chat template

The model was trained with this exact template (see `src/basisllm/prompts.py`):

```text
<|system|>SYSTEM_PROMPT<|end|><|user|>QUESTION<|end|><|assistant|>ANSWER<|end|>
```

If you wire it into another harness, keep this template and use `build_prompt(question)` from `basisllm.prompts`. Stop generation at `<|end|>`. Special tokens other than `<|end|>` are suppressed by the sampler.

## Run with llama.cpp (GGUF, no PyTorch/Python required)

`basis-mini-clean-mini-f16.gguf` runs in llama.cpp and other GGUF-capable runtimes because the from-scratch GPT maps directly onto llama.cpp's `llama` graph: RMSNorm, adjacent-pair (GGML "normal") RoPE, SwiGLU, causal attention, tied embeddings. The GGUF stores 56 tensors — F16 matrices plus F32 norms, with no duplicate `output.weight` because `token_embeddings` is tied — and embeds the tokenizer and chat template.

```powershell
# chat mode (llama.cpp b13368+ defaults to chat when the GGUF has a chat template; older builds: add -cnv)
llama-cli -m models\clean_mini\basis-mini-clean-mini-f16.gguf -st --temp 0.3 --top-p 0.9 --top-k 40 -n 220 -s 42

# or start a local llama.cpp server
llama-server -m models\clean_mini\basis-mini-clean-mini-f16.gguf --port 8080
```

The embedded chat template emits the exact training format, inserting the canonical BasisMini system prompt when no system message is supplied:

```text
<|system|>SYSTEM_PROMPT<|end|><|user|>QUESTION<|end|><|assistant|>ANSWER<|end|>
```

- **Sampling:** use temperature **0.2–0.4** (same as `chat_cli`); higher temperatures can drift to a neighbouring card topic. Generation stops on `<|end|>` (EOS id 4).
- **Import in other runtimes:** LM Studio / Ollama / llama.cpp can import this GGUF; keep the template/system prompt equivalent if your runtime overrides it. Verified directly in this project with llama.cpp build `b13368` (CPU x64).
- **Validation (`reports/gguf_validation.json`):** on four prompts (SM59, SM37, STMS, SU53), llama.cpp token IDs match the PyTorch tokenizer exactly and greedy outputs for both F32 and F16 GGUFs match the PyTorch model exactly; chat-template mode was also verified in `llama-cli`. Non-ASCII text tokenized identically on extra spot checks, but llama.cpp uses its own GPT-2 pre-tokenizer regex, so exotic Unicode could differ — use the Python harness if exact tokenizer parity is required.
- **Why no Q/K permutation?** llama.cpp's `llama` architecture rotates consecutive channel pairs `(0,1), (2,3), ...` — the same convention as `apply_rope` in `src/basisllm/model.py`. Hugging Face Llama checkpoints need a Q/K permutation because they use split-half pairs; this model does not.
- **Re-export:** install the optional `gguf` package (`uv pip install -e ".[gguf]"` or `.[dev]`) and run `.venv\Scripts\python.exe scripts\export_gguf.py` (add `--outtype f32 --out path.gguf` for an F32 file for logit checks). Re-export is byte-identical and covered by `tests/test_gguf.py`.

## Download

- Cloned repository: `models/clean_mini/best.pt`, `tokenizer.json` and `basis-mini-clean-mini-f16.gguf` are already included.
- [GitHub Release **v0.3.0**](https://github.com/Shally1986/sap-basis-mini-gpt/releases/tag/v0.3.0): assets `best.pt`, `tokenizer.json` and `basis-mini-clean-mini-f16.gguf`.
- Direct raw download: `https://github.com/Shally1986/sap-basis-mini-gpt/raw/main/models/clean_mini/best.pt`, `.../tokenizer.json` (keep them in the same folder) and `.../basis-mini-clean-mini-f16.gguf`.

## Limitations (read before using)

- 5.34M parameters, trained on ~1,800 synthetic Q&A pairs covering 26 curated Basis cards; it is a **research/engineering PoC**, not an SAP Basis expert.
- It can confuse similar cards (e.g. "job cancelled" vs "job stuck as scheduled") especially at higher temperature. Prefer temperature 0.2–0.4 and verify output.
- It has no retrieval, no SAP Note lookup, no live SAP access, no multi-turn memory. The chat template is single-turn chat format even though it accepts a messages list.
- For trustworthy, cited answers on covered topics use the **retrieval-grounded helper** (`app.py` locally / `spaces/hf_space` public static demo); this tiny model is the experimental from-scratch chatting artifact.
- Not affiliated with or endorsed by SAP SE. Never use as production SAP advice.
