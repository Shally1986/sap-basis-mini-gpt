# Deployment — Public-Safe Static Space + Downloadable Clean Model

Two public-safe artifacts are published outside the local-only v2 setup:

| Artifact | Where | What it contains |
|---|---|---|
| **Static Hugging Face Space** | https://huggingface.co/spaces/shally1986/sap-basis-mini-gpt-demo · direct: https://shally1986-sap-basis-mini-gpt-demo.static.hf.space | Browser-only BM25 grounded helper over 26 curated cards + cited answer + sources panel |
| **Clean tiny chat model** | `models/clean_mini/{best.pt,tokenizer.json,basis-mini-clean-mini-f16.gguf}` in GitHub; GitHub Release **v0.3.0** assets | 5.34M from-scratch chat model trained ONLY on MIT synthetic Q&A + `basisllm.chat_cli` harness + llama.cpp-compatible F16 GGUF |

Both exclude the local Hugging Face dataset, local dataset excerpts and the dataset-derived v2 checkpoints.
Only original curated cards, synthetic Q&A derived from them, and tools/models trained solely on that synthetic Q&A are public.

## 1. Static Hugging Face Space

Hugging Face now returns **HTTP 402** when creating Gradio/Docker Spaces on the free tier; only **Static Spaces** are free. The public demo is therefore pure HTML/CSS/JS with no backend or PyTorch:

```text
spaces/hf_space/
├── index.html        # page, accessible form/answer/sources
├── styles.css        # responsive dark theme, no external CDNs/fonts
├── grounding.js      # pure-JS BM25 + confidence gates + deterministic cited composer
├── app.js            # UI logic, example picker, safe markdown renderer
├── kb_data.js        # generated from basis_kb.yaml by scripts/sync_public_space.py
├── basis_kb.yaml     # exact copy of the 26 curated cards (MIT)
└── README.md         # HF Static Space metadata (sdk: static, app_file: index.html)
```

### Public-safety boundaries (enforced by tests)

- No `.pt`, `.parquet`, `.bin`, `.jsonl`, `.py` or `data/` files in `spaces/hf_space/`.
- `kb_data.js` must equal `basis_kb.yaml`, which must equal `knowledge/basis_kb.yaml` by SHA-256.
- No external `http(s)` assets/CDNs in `index.html`; runs offline after page load.
- JS retrieval must match the curated-only local evaluation: **52/52 curated top-1 + 6/6 out-of-scope refusals** (Node parity test `tests/check_public_space.cjs`).
- No tiny-LLM panel, no dataset excerpts, no reference to checkpoint loading.

### Sync, test and upload

```powershell
.venv\Scripts\python.exe scripts\sync_public_space.py
.venv\Scripts\ruff.exe check spaces\hf_space
.venv\Scripts\python.exe -m pytest -q tests\test_public_space.py

# login once (browser/device flow; token is saved outside the repo)
.venv\Scripts\hf.exe auth login

# static Space under account shally1986
.venv\Scripts\hf.exe repos create shally1986/sap-basis-mini-gpt-demo --type space --sdk static --public
.venv\Scripts\hf.exe upload shally1986/sap-basis-mini-gpt-demo spaces\hf_space . --repo-type space --commit-message add-public-safe-static-demo
.venv\Scripts\hf.exe spaces info shally1986/sap-basis-mini-gpt-demo
```

Local preview (optional):

```powershell
.venv\Scripts\python.exe -m http.server 7862 --directory spaces\hf_space
# open http://127.0.0.1:7862/index.html
```

Verification on the live Space: page loads at the static host, form submit returns `[KB-13] Background job cancelled in SM37` with sources for the default example, status reports “26 curated cards (public-safe mode, runs in your browser)”, and no network calls occur after initial static assets load.

## 2. Clean public chat model (GitHub)

- Files: `models/clean_mini/best.pt` (23,493,304 bytes, SHA-256 `cec71ebb…`), `models/clean_mini/tokenizer.json`, and `models/clean_mini/basis-mini-clean-mini-f16.gguf` (10,763,392 bytes, SHA-256 `990398f8…`).
- Trained **only** on the 2,000 MIT synthetic Q&A pairs (1,792 train / 208 val by card-stratified split), with a fresh BPE tokenizer trained on 2,033,852 clean chars.
- 5.34M params, 6 layers × 256, context 1,024, vocab 2,048; best val loss 0.7563 / ppl 2.13 at step 570; 75.4 s on an 8 GB NVIDIA GPU; peak VRAM 975.9 MB.
- Model card: `models/clean_mini/README.md`. Training script: `scripts/train_clean_chat.py`. GGUF exporter: `scripts/export_gguf.py`. Reports: `reports/{training_clean_mini,eval_clean_mini,clean_model_data,gguf_validation}.json`.
- Distributed directly in the repository and as assets of [GitHub Release **v0.3.0**](https://github.com/Shally1986/sap-basis-mini-gpt/releases/tag/v0.3.0) (`best.pt` 23,493,304 bytes + `tokenizer.json` 58,901 bytes + `basis-mini-clean-mini-f16.gguf` 10,763,392 bytes).
- The v2 dataset-trained checkpoints (`checkpoints/mini`, `checkpoints/base`, `checkpoints/v1`) are **not** published.

### Chat harness

```powershell
.venv\Scripts\python.exe -m basisllm.chat_cli --question "My background job was cancelled in SM37. What should I check first?"
.venv\Scripts\python.exe -m basisllm.chat_cli          # interactive single-turn loop
```

- Harness defaults: temperature **0.3** (recommended 0.2–0.4), top-p 0.9, top-k 40, max 220 new tokens, seed 42.
- Python snippet, chat template and limitations are documented in `models/clean_mini/README.md`.
- Note: lower temperature avoids topic drift; at temperature 0.6+ the tiny model can slip to a neighboring card topic. It is a research PoC, not an SAP advisor.

### GGUF / llama.cpp

Where the PyTorch runtime is not available, use the F16 GGUF with llama.cpp, LM Studio, Ollama or any GGUF-capable runtime:

```powershell
# chat mode; llama.cpp b13368+ auto-detects the embedded template (older builds: add -cnv)
llama-cli -m models\clean_mini\basis-mini-clean-mini-f16.gguf -st --temp 0.3 --top-p 0.9 --top-k 40 -n 220 -s 42

# optional local server
llama-server -m models\clean_mini\basis-mini-clean-mini-f16.gguf --port 8080
```

- **Why it maps cleanly:** llama.cpp's `llama` architecture is RMSNorm + RoPE + causal attention + SwiGLU with tied embeddings. Our GPT uses the same building blocks, and its adjacent-pair RoPE matches GGML's NORMAL RoPE, so Q/K rows need no permutation (unlike Hugging Face Llama checkpoints, which use split-half RoPE). Tied embeddings omit `output.weight`; llama.cpp reuses `token_embd.weight`.
- **GGUF contents:** architecture `llama`, 6 layers × 256d, 4 heads, head dim 64, FFN 704, context 1,024, vocab 2,048, RMS eps 1e-6, RoPE base 10000; 56 tensors (F16 matrices + F32 norms); `tokenizer.ggml.model=gpt2`, pre-tokenizer `gpt-2`, 2,048 tokens, 1,787 merges, special ids pad 0 / system 1 / user 2 / assistant 3 / end 4; EOS id 4; embedded Jinja chat template that reproduces the canonical training prompt (and injects the default system prompt if none is supplied).
- **Validation:** `reports/gguf_validation.json` — llama.cpp build `b13368` CPU x64 loaded both F32 and F16 exports; on 4 prompts (SM59, SM37, STMS, SU53) token IDs were identical to `ByteBPETokenizer`, and greedy outputs were identical to PyTorch for both F32 and F16. `llama-cli` chat-template mode was verified on SM59 (same greedy answer).
- **Re-export:** `.venv\Scripts\python.exe scripts\export_gguf.py` (requires `gguf>=0.19`, included in `[dev]` and `[gguf]`). Output is byte-identical; covered by `tests/test_gguf.py` (checksum, metadata, tokenizer fields, per-tensor parity with `best.pt`, reproducible export).
- **Caveats:** tiny synthetic-Q&A model — same limits as above; keep temperature 0.2–0.4. Non-ASCII prompts matched in spot checks, but llama.cpp uses its own GPT-2 pre-tokenizer regex, so exotic Unicode can tokenize differently from the Python tokenizer; use `chat_cli` if exact parity matters. Ubuntu CI does not run llama.cpp; it verifies the GGUF structure/tensors with `gguf`.

## Free-tier behaviour

- Static Space: free, runs entirely in the visitor browser, no backend compute, no sleep/cold-start model loading (the static host may still cold-start at CDN level only).
- No Gradio PRO subscription is required for Static Spaces (Gradio Spaces on free `cpu-basic` returned 402 during this session).

## Screenshot

`reports/figures/space_screenshot.png` — live local verification of the static Space content; the public URL returned `[KB-13]` with sources on first submit.
