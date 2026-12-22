# BasisMini Clean Mini Chat — public-safe 5.34M model

This directory contains a **clean, downloadable from-scratch tiny chat model** that can be used in a harness for chatting.

| File | Size | Notes |
|---|---:|---|
| `best.pt` | 23,493,304 bytes | self-contained PyTorch checkpoint: model weights + model/training config + metadata |
| `tokenizer.json` | 58,901 bytes | byte-level BPE tokenizer trained from scratch on the clean synthetic training text |
| `README.md` | — | this model card |

- **SHA-256 of `best.pt`:** `cec71ebbdda5c31fe1c54740f7fca06d263b4cf3a8dab0e07139ed090fe6b413`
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
| Training time / hardware | 75.4 s on 8 GB NVIDIA GPU · peak VRAM 975.9 MB |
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

## Download

- Cloned repository: `models/clean_mini/best.pt` and `tokenizer.json` are already included.
- [GitHub Release **v0.3.0**](https://github.com/Shally1986/sap-basis-mini-gpt/releases/tag/v0.3.0): assets `best.pt` and `tokenizer.json`.
- Direct raw download: `https://github.com/Shally1986/sap-basis-mini-gpt/raw/main/models/clean_mini/best.pt` and `.../tokenizer.json` (keep them in the same folder).

## Limitations (read before using)

- 5.34M parameters, trained on ~1,800 synthetic Q&A pairs covering 26 curated Basis cards; it is a **research/engineering PoC**, not an SAP Basis expert.
- It can confuse similar cards (e.g. "job cancelled" vs "job stuck as scheduled") especially at higher temperature. Prefer temperature 0.2–0.4 and verify output.
- It has no retrieval, no SAP Note lookup, no live SAP access, no multi-turn memory.
- For trustworthy, cited answers on covered topics use the **retrieval-grounded helper** (`app.py` locally / `spaces/hf_space` public static demo); this tiny model is the experimental from-scratch chatting artifact.
- Not affiliated with or endorsed by SAP SE. Never use as production SAP advice.
