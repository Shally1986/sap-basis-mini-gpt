# Setup and Environment

Everything project-specific lives inside the repository folder.

## Environment

| Component | Value |
|---|---|
| GPU | NVIDIA, 8 GB VRAM |
| Project Python | CPython 3.12.15 (uv-managed, stored in `.python/`) |
| PyTorch | 2.16.0+cu132 (CUDA 13.2 runtime bundled with the wheel) |
| bf16 GPU check | Passed (`scripts/check_env.py`) |
| Gradio | 6.34.0 |
| python-pptx | 1.0.2 |
| pandas / pyarrow | 3.1.2 / 27.0.0 |
| GitHub CLI | 2.108.0 (installed with winget) |

No CUDA toolkit, WSL or Docker was needed: the PyTorch CUDA wheel bundles the GPU runtime libraries.

## Workspace-local layout

```text
sap-basis-mini-gpt/
├── .venv/            project virtual environment (gitignored)
├── .python/          uv-managed CPython 3.12 (gitignored)
├── .cache/           uv / build caches kept inside workspace (gitignored)
├── data/             downloaded raw + processed JSONL (gitignored)
├── checkpoints/      tokenizer + best/latest .pt (gitignored)
├── runs/             per-step metrics JSONL (gitignored)
├── knowledge/        curated KB cards + retrieval eval + synthetic Q&A (committed)
│   └── synthetic/    2,000 synthetic pairs + manifest (committed)
├── reports/          v2 metrics/plots/screenshots + v1 archive (committed)
├── docs/             documentation (committed)
├── slides/           deck generator + final PPTX (committed)
└── src/basisllm/     package source
```

### v2 additions (retrieval + synthetic data)

- **Retrieval helper:** pure-Python BM25 in `src/basisllm/retrieval.py`; no extra dependencies. Indexes `knowledge/basis_kb.yaml` and, when present, cleaned sections in `data/processed/`. Index build ~2.3 s; answers ~15 ms.
- **Synthetic generation:** `scripts/generate_synthetic.py` calls the locally installed OpenCode CLI (found on `PATH`, or via the `OPENCODE_CLI` environment variable) in JSON event mode (`run --model ... --format json --archived`). No API key was added to the repo or environment.
- **Free-model usage limits:** the generic `opencode/*-free` endpoint hit a workspace usage limit (HTTP 429, retryAfter ~70 min) after early testing. The final 988 external pairs came from the zero-cost **OpenCode Go** models `opencode-go/subq-savant-1.4-free`, `opencode-go/iceman-contributor-free`, and `opencode-go/beam-contributor` (all listed at $0/1M input/output/cache; verified via model catalogue and OpenCode pricing docs). `beam-contributor` is a limited-time/limited-region free contributor model.
- **Generation run:** 130 calls (5 per card × 26 cards, 12 pairs per call), 6 workers, ~19 minutes; raw cache in gitignored `data/synthetic_cache_go/`; 15 candidates rejected by validation.
- **Synthetic Q&A** is committed (public-safe, MIT); raw HF data, processed JSONL, tokenizer and checkpoints remain local/gitignored.
- **Hugging Face auth (for Space/model deployment):** `.venv\Scripts\hf.exe auth login` completed via device flow as `shally1986`; token stored outside the repo.
- **Static Space vs Gradio:** HF returned HTTP 402 for a free `cpu-basic` Gradio Space (PRO required), so the public demo is a free **Static Space** (`spaces/hf_space/`, pure HTML/CSS/JS). Live: https://huggingface.co/spaces/shally1986/sap-basis-mini-gpt-demo.
- **Clean public chat model:** `scripts/train_clean_chat.py` trained a 5.34M model only on MIT synthetic Q&A (no HF dataset), saved to `models/clean_mini/` and committed; harness `python -m basisllm.chat_cli`. Details in `docs/deployment.md`.
- **GGUF export / llama.cpp:** `gguf>=0.19` is in the `[dev]` extra (and a `[gguf]` extra). `scripts/export_gguf.py` writes the llama.cpp-compatible F16 GGUF to `models/clean_mini/basis-mini-clean-mini-f16.gguf`; llama.cpp build `b13368` (Windows CPU x64 binary downloaded to the temp folder, not committed) was used for local parity validation recorded in `reports/gguf_validation.json`. CI checks GGUF metadata/tensors/reproducibility with `pytest`, not the llama.cpp binary.

## What was installed and how

1. **GitHub CLI** (the only system-level install):

   ```powershell
   winget install --id GitHub.cli --source winget --accept-package-agreements --accept-source-agreements
   ```

   Existing terminals may need to be reopened before `gh` is on `PATH`.

2. **Workspace-local Python 3.12 + venv** (no system Python changes):

   ```powershell
   $env:UV_PYTHON_INSTALL_DIR = "$PWD\.python"
   $env:UV_CACHE_DIR = "$PWD\.cache\uv"
   uv python install 3.12
   uv venv --python 3.12 .venv
   ```

3. **PyTorch with CUDA** (auto-selected wheel backend):

   ```powershell
   $env:UV_CACHE_DIR = "$PWD\.cache\uv"
   uv pip install torch --torch-backend=auto
   ```

   Result: `torch==2.16.0+cu132` with CUDA 13.2 wheels. The first download took a long time and had to be re-run; the second run reused the uv cache and succeeded.

4. **Project package + dependencies**:

   ```powershell
   uv pip install -e ".[dev]"
   ```

5. **Verification**:

   ```powershell
   .venv\Scripts\python.exe scripts\check_env.py
   .venv\Scripts\python.exe -m pytest -q
   ```

   `scripts/check_env.py` confirms `torch.cuda.is_available() == true`, GPU name, 8.0 GB VRAM, compute capability 8.9, mathematical bf16 matrix multiply on CUDA, and free VRAM.

## GitHub configuration

- The repository uses a **repo-local** Git identity: `Shally1986 <136083751+Shally1986@users.noreply.github.com>`.
- GitHub CLI commands were authenticated outside the repository; no token was printed, logged or committed.
- Public repository: **https://github.com/Shally1986/sap-basis-mini-gpt**. v1 was pushed first; v2 adds the curated KB, retrieval helper, synthetic Q&A, full-data retrain and updated reports/docs/deck.
- The public repository contains **code, curated KB, synthetic Q&A, docs and reports only**. `data/`, `checkpoints/`, `runs/`, `.venv/`, `.python/` and `.cache/` are ignored by `.gitignore`.
- CI: `.github/workflows/ci.yml` runs ruff + pytest on CPU PyTorch; v1 and v2 pushes both passed.

## Notes and gotchas

- Close other GPU-heavy apps before training if VRAM is tight. Training peaked under 2 GB allocated.
- Use a new terminal for `gh` if the installer updated `PATH`.
- Keep tokens/secrets out of the repo. Do not commit raw dataset files, cleaned data or checkpoints.
- Prefer the scripts under `scripts/` over inline Python one-liners.
