# Runbook — Reproduce BasisMini v2 (Grounded Helper + Full-Data Tiny LLM)

All commands are PowerShell, run from the repository root:

```powershell
cd sap-basis-mini-gpt
```

> Raw Hugging Face data, processed JSONL, tokenizer files and checkpoints are local/gitignored. Curated cards and the 2,000 synthetic Q&A pairs are committed and public-safe.

## 1. Environment (one-time; already done)

```powershell
$env:UV_PYTHON_INSTALL_DIR = "$PWD\.python"
$env:UV_CACHE_DIR = "$PWD\.cache\uv"
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install torch --torch-backend=auto
uv pip install -e ".[dev]"
.venv\Scripts\python.exe scripts\check_env.py
```

Expected: `cuda_available: true`, `gpu_name: 8 GB NVIDIA GPU`, `bf16_matmul_ok: true`.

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

Artifacts: `checkpoints/<name>/{best.pt,latest.pt,tokenizer.json}` (local), `runs/<name>/metrics.jsonl` (local), `reports/training_<name>.json` (committed). v1 checkpoints were preserved under `checkpoints/v1/` on a local GPU; v1 reports under `reports/v1/`.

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

## 10. Tests, lint and deck

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\ruff.exe check src tests app.py scripts slides
.venv\Scripts\python.exe slides\build_deck.py
```

- 17 fast CPU tests: tokenizer, model, packed data, retrieval/KB, synthetic integrity, generation parity.
- CI (`.github/workflows/ci.yml`) runs ruff + pytest on CPU PyTorch.
- `slides/build_deck.py` rebuilds `slides/SAP_Basis_Mini_GPT_PoC.pptx` from `reports/` and `reports/figures/`.

## Artifact index

| Path | Committed? | Contents |
|---|---|---|
| `knowledge/basis_kb.yaml`, `retrieval_eval.yaml` | Yes | curated cards + retrieval eval set |
| `knowledge/synthetic/` | Yes | 2,000 synthetic Q&A + manifest |
| `data/` | No | raw parquet, processed, training, synthetic eval, caches |
| `checkpoints/` | No | tokenizer v2, mini/base v2, v1 backups |
| `reports/` | Yes | metrics, charts, screenshots, v1 archive |
| `slides/SAP_Basis_Mini_GPT_PoC.pptx` | Yes | final process deck |

## Reset (destructive)

```powershell
Remove-Item -Recurse -Force data, checkpoints, runs
```

Then rerun steps 2–8.
