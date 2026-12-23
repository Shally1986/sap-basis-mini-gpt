# Runbook — Reproduce BasisMini v2 (Grounded Helper + Full-Data Tiny LLM)

All commands are PowerShell, run from the repository root:

```powershell
cd sap-basis-mini-gpt
```

> Raw Hugging Face data, processed JSONL, tokenizer files and checkpoints are local/gitignored. Curated cards and the 2,000 synthetic Q&A pairs are committed and public-safe.

## 1. Environment (one-time)

```powershell
$env:UV_PYTHON_INSTALL_DIR = "$PWD\.python"
$env:UV_CACHE_DIR = "$PWD\.cache\uv"
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install torch --torch-backend=auto
uv pip install -e ".[dev]"
.venv\Scripts\python.exe scripts\check_env.py
```

Expected: `cuda_available: true`, `gpu_name:` your GPU, `bf16_matmul_ok: true`.

## 2. Real dataset v2 (all kept rows, no character cap)

```powershell
.venv\Scripts\python.exe scripts\prepare_data.py
```

- Downloads only `data/train-00000-of-00001.parquet` into `data/raw/` (never `trans.csv`).
- Drops 181 short rows, 108 PII rows and 65 duplicates; **keeps all lengths** (121 rows >12k chars, 32 >24k, max 264,923 chars).
- Writes `data/processed/{train,val,test}.jsonl` (2,861 / 358 / 358) and `reports/data_stats.json`.

## 3. Curated KB and synthetic Q&A (already committed)

- `knowledge/basis_kb.yaml` — 26 original cards.
- `knowledge/retrieval_eval.yaml` — 52 curated + 6 out-of-scope evaluation questions.
- `knowledge/synthetic/{train.jsonl, test_unseen_cards.jsonl, manifest.json}` — 1,693 train + 307 unseen-card test pairs.

To regenerate the 2,000 synthetic pairs (optional; needs `opencode-cli.exe` and zero-cost OpenCode Go model access; free-tier limits may apply):

```powershell
.venv\Scripts\python.exe scripts\generate_synthetic.py
```

The CLI is found on `PATH`; otherwise set `OPENCODE_CLI` to its full path.

- Uses `opencode-go/subq-savant-1.4-free`, `opencode-go/iceman-contributor-free`, `opencode-go/beam-contributor` (all $0/1M per OpenCode pricing; `beam-contributor` is limited-time/region).
- 130 calls total (5 per card, 12 pairs per call, 6 workers) took ~19 min in this session.
- Raw responses are cached locally in `data/synthetic_cache_go/` (gitignored); committed outputs are validated against source cards (allowed tcodes only, no SAP Notes, no meta text, overlap checks). 15 external candidates were rejected in the committed run.

## 4. Build v2 training files and tokenizer

```powershell
.venv\Scripts\python.exe scripts\prepare_training_v2.py
.venv\Scripts\python.exe scripts\build_tokenizer.py
```

Expected:

- `data/training/train.jsonl` = 2,861 real + 1,693 synthetic = 4,554 examples; `val/test` = 358 real sections each; `data/training_synth_eval/test.jsonl` = 307 pairs; summary in `reports/training_data_v2.json`.
- Tokenizer: BPE on **100% of 10,601,005 characters** (no cap), ~10 s, vocab 2,048, 1,787 merges → `checkpoints/tokenizer.json`; stats in `reports/tokenizer_stats.json`.

## 5. Train the tiny LLMs (v2)

```powershell
.venv\Scripts\python.exe -m basisllm.train --config configs\mini.yaml
.venv\Scripts\python.exe -m basisllm.train --config configs\base.yaml
```

Expected (8 GB NVIDIA GPU, bf16; configs use `data_dir: data/training`):

| Run | Planned steps | Best step | Best val loss / ppl | Wall time | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `mini` | 1,930 | 1,380 | 3.1096 / 22.41 | 192.5 s | 1,919.6 MB |
| `base` | 2,580 | 1,300 | 3.1243 / 22.74 | 157.0 s | 1,494.2 MB |

Artifacts: `checkpoints/<name>/{best.pt,latest.pt,tokenizer.json}` (local), `runs/<name>/metrics.jsonl` (local), `reports/training_<name>.json` (committed). v1 checkpoints were preserved locally under `checkpoints/v1/`; v1 reports under `reports/v1/`.

## 6. Evaluate tiny LLMs v2

```powershell
# real held-out sections
.venv\Scripts\python.exe -m basisllm.evaluate --checkpoint checkpoints\mini\best.pt --samples 2
.venv\Scripts\python.exe -m basisllm.evaluate --checkpoint checkpoints\base\best.pt --samples 2

# synthetic Q&A from 4 unseen cards (not in synthetic training)
.venv\Scripts\python.exe -m basisllm.evaluate --checkpoint checkpoints\mini\best.pt --data-dir data\training_synth_eval --splits test --samples 2 --out reports\eval_synth_mini.json
.venv\Scripts\python.exe -m basisllm.evaluate --checkpoint checkpoints\base\best.pt --data-dir data\training_synth_eval --splits test --samples 2 --out reports\eval_synth_base.json
```

Expected:

| Model | Real val ppl | Real test ppl | Synthetic unseen-card ppl |
|---|---:|---:|---:|
| `mini` | 22.41 | 20.18 | 44.00 |
| `base` | 22.74 | 20.51 | 40.72 |

## 7. Evaluate retrieval-grounded helper

```powershell
.venv\Scripts\python.exe scripts\evaluate_retrieval.py
.venv\Scripts\python.exe -m basisllm.retrieval "Transport import in STMS fails with return code 8"
```

Expected `reports/retrieval_eval.json`: 58 cases (52 curated + 6 out-of-scope); top-1/top-3/MRR = 100%/100%/1.000; grounded-answer accuracy 100%; OOS no-match 100%; 26 cards + 3,577 dataset sections; index ~2.3 s; mean answer ~15 ms.

## 8. Reports / charts

```powershell
.venv\Scripts\python.exe scripts\make_report.py
```

Regenerates `reports/summary.json` and `reports/figures/{training_curves,model_comparison,data_overview,results_overview}.png`.

## 9. Local combined demo (Layout A)

```powershell
.venv\Scripts\python.exe app.py --port 7860
```

Open `http://127.0.0.1:7860`.

- Enter a question or select an example dropdown; press **Get grounded answer**.
- Main output: cited, deterministic grounded answer + status line + **Retrieved sources** panel.
- Separate accordion: **Experimental: from-scratch tiny LLM note** (mini v2 / base v2, sampling controls). Output is marked unverified and never used for the grounded answer.
- Use `--checkpoint` or `BASISLLM_CHECKPOINT` to choose the default tiny-LLM checkpoint. `--share` creates a temporary public Gradio link; **not recommended** for this dataset.

## 10. Public-safe static Hugging Face Space

```powershell
.venv\Scripts\python.exe scripts\sync_public_space.py
.venv\Scripts\ruff.exe check spaces\hf_space
.venv\Scripts\python.exe -m pytest -q tests\test_public_space.py

# optional local static preview -> http://127.0.0.1:7862/index.html
.venv\Scripts\python.exe -m http.server 7862 --directory spaces\hf_space
```

- `sync_public_space.py` copies `knowledge/basis_kb.yaml` to `spaces/hf_space/` and regenerates `kb_data.js`; no `.pt/.parquet/.bin/.jsonl/data` files are allowed there.
- `tests/test_public_space.py` checks boundary rules plus JS parity with Node (`tests/check_public_space.cjs`): **52/52 curated + 6/6 out-of-scope**.
- Free-tier note: creating a **Gradio** Space on free `cpu-basic` returned HTTP 402 (PRO required); **Static Spaces** are free. The public Space is fully client-side (HTML/CSS/JS, no backend, no PyTorch).
- Live Space: https://huggingface.co/spaces/shally1986/sap-basis-mini-gpt-demo · direct https://shally1986-sap-basis-mini-gpt-demo.static.hf.space
- To redeploy after changes:

```powershell
.venv\Scripts\hf.exe auth login   # once; token stored outside repo
.venv\Scripts\hf.exe upload shally1986/sap-basis-mini-gpt-demo spaces\hf_space . --repo-type space --commit-message update-public-demo
.venv\Scripts\hf.exe spaces info shally1986/sap-basis-mini-gpt-demo
```

See `docs/deployment.md` for details.

## 11. Clean downloadable chat model (public-safe, synthetically trained)

This trains a fresh 5.34M model using ONLY the MIT synthetic Q&A (no local HF dataset, no v2 weights):

```powershell
.venv\Scripts\python.exe scripts\train_clean_chat.py
.venv\Scripts\python.exe -m basisllm.evaluate --checkpoint models\clean_mini\best.pt --data-dir data\clean_chat --splits val --samples 3 --max-new-tokens 220 --out reports\eval_clean_mini.json
```

Expected: 1,792 train / 208 val synthetic pairs; tokenizer on 2,033,852 clean chars; best val loss ~0.7563 / ppl ~2.13 at step 570; ~75 s; `models/clean_mini/{best.pt,tokenizer.json}`; reports `training_clean_mini.json`, `eval_clean_mini.json`, `clean_model_data.json`.

Chat harness (model files are committed; also attached to GitHub Release `v0.3.0`):

```powershell
.venv\Scripts\python.exe -m basisllm.chat_cli
.venv\Scripts\python.exe -m basisllm.chat_cli --question "SM59 RFC connection test fails after a password change"
```

- Defaults: temperature **0.3** (recommended 0.2–0.4), top-p 0.9, top-k 40, max 220 new tokens. Higher temperature can drift to a neighbouring card topic.
- Clean public model only; the v2 dataset-trained checkpoints remain local.
- Model card: `models/clean_mini/README.md`.

### GGUF export for llama.cpp

```powershell
.venv\Scripts\python.exe scripts\export_gguf.py
.venv\Scripts\python.exe -m pytest -q tests\test_gguf.py

# run without Python/PyTorch (llama.cpp; b13368 auto-detects the embedded template)
llama-cli -m models\clean_mini\basis-mini-clean-mini-f16.gguf -st --temp 0.3 --top-p 0.9 --top-k 40 -n 220 -s 42
```

Expected: `models/clean_mini/basis-mini-clean-mini-f16.gguf` 10,763,392 bytes, SHA-256 `990398f87d8fa4ecfc73ab8430f0f6fe4c810d7e1487ababa354388964c5c04c`; 56 tensors, 2,048 tokens, 1,787 merges. F16 matrices + F32 norms, tied embeddings (no `output.weight`), embedded chat template. Local llama.cpp `b13368` validation (F32 and F16 vs PyTorch): exact token IDs and greedy outputs on 4 prompts — `reports/gguf_validation.json`. Re-export is byte-identical and checked by tests. `gguf>=0.19` is included in `[dev]` and `[gguf]` extras.

## 12. Tests, lint and deck

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\ruff.exe check src tests app.py scripts slides spaces\hf_space
.venv\Scripts\python.exe slides\build_deck.py
```

- 23 fast tests: tokenizer, model, packed data, retrieval/KB, synthetic integrity, clean public model load/generation, GGUF metadata/tensor parity/reproducible export, static Space boundaries + JS parity, generation parity.
- CI (`.github/workflows/ci.yml`) runs ruff + pytest on CPU PyTorch (including `gguf` package for GGUF metadata/tensor/re-export checks; no llama.cpp binary needed).
- `slides/build_deck.py` rebuilds `slides/SAP_Basis_Mini_GPT_PoC.pptx` (19 slides) from `reports/` and `reports/figures/`.

## Artifact index

| Path | Committed? | Contents |
|---|---|---|
| `knowledge/basis_kb.yaml`, `retrieval_eval.yaml` | Yes | curated cards + retrieval eval set |
| `knowledge/synthetic/` | Yes | 2,000 synthetic Q&A + manifest |
| `models/clean_mini/` | Yes | clean public 5.34M chat model (`best.pt`, `tokenizer.json`, F16 GGUF for llama.cpp, model card) |
| `spaces/hf_space/` | Yes | public-safe static HF Space files |
| `data/` | No | raw parquet, processed, training, clean_chat, synthetic eval, caches |
| `checkpoints/` | No | tokenizer v2, mini/base v2, v1 backups (dataset-derived — never published) |
| `reports/` | Yes | metrics, GGUF validation, charts, screenshots, v1 archive |
| `slides/SAP_Basis_Mini_GPT_PoC.pptx` | Yes | final 19-slide process deck |

## Reset (destructive)

```powershell
Remove-Item -Recurse -Force data, checkpoints, runs
```

Then rerun steps 2–8.
