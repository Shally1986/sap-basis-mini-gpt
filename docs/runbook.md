# Runbook — Reproduce BasisMini from a Fresh Clone

All commands are PowerShell, run from the repository root:

```powershell
cd sap-basis-mini-gpt
```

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

## 2. Data preparation (downloads the dataset locally)

```powershell
.venv\Scripts\python.exe scripts\prepare_data.py
```

What it does:

- downloads only `data/train-00000-of-00001.parquet` from `orkungedik/SAP-basis-dataset` into `data/raw/` (gitignored);
- never downloads `trans.csv`;
- removes PII/contact rows, short/long rows and duplicates;
- writes `data/processed/{train,val,test}.jsonl` and `reports/data_stats.json`.

Expected summary: 3,931 source rows → 3,456 kept; splits 2,765 / 346 / 345 (80.0% / 10.0% / 10.0%).

> Re-running overwrites `reports/data_stats.json` deterministically (seed 42). Raw and processed data stay local and are gitignored.

## 3. Tokenizer (from scratch)

```powershell
.venv\Scripts\python.exe scripts\build_tokenizer.py --vocab-size 2048 --max-chars 4000000
```

Expected: ~5.5 s; vocab 2,048; 1,787 merges; `checkpoints/tokenizer.json`; stats in `reports/tokenizer_stats.json`.

## 4. Train

```powershell
.venv\Scripts\python.exe -m basisllm.train --config configs/mini.yaml
.venv\Scripts\python.exe -m basisllm.train --config configs/base.yaml
```

Expected (8 GB NVIDIA GPU, bf16):

| Run | Time | Best val loss | Best val ppl | Peak VRAM |
|---|---:|---:|---:|---:|
| mini | ~156 s | 3.0326 (step 1160) | 20.75 | 1,916.6 MB |
| base | ~125 s | 3.0155 (step 1020) | 20.40 | 1,491.1 MB |

Artifacts per run:

- `checkpoints/<name>/best.pt`, `latest.pt`, `tokenizer.json` (self-contained checkpoint dir; all gitignored);
- `runs/<name>/metrics.jsonl` (every training step + eval, gitignored);
- `reports/training_<name>.json` (committed summary).

Training logs print every 10 steps and at every evaluation. Early stopping uses patience 3 evaluations without validation improvement.

## 5. Evaluate

```powershell
.venv\Scripts\python.exe -m basisllm.evaluate --checkpoint checkpoints/mini/best.pt --samples 3 --max-new-tokens 180
.venv\Scripts\python.exe -m basisllm.evaluate --checkpoint checkpoints/base/best.pt --samples 3 --max-new-tokens 180
```

Outputs: `reports/eval_mini.json`, `reports/eval_base.json` (metrics + sample generations).

Expected metrics:

| Model | Val loss | Val ppl | Test loss | Test ppl |
|---|---:|---:|---:|---:|
| mini | 3.0326 | 20.75 | 2.9215 | 18.57 |
| base | 3.0155 | 20.40 | 2.9005 | 18.18 |

## 6. Reports and plots

```powershell
.venv\Scripts\python.exe scripts\make_report.py
```

Regenerates:

- `reports/summary.json`
- `reports/figures/training_curves.png`
- `reports/figures/model_comparison.png`
- `reports/figures/data_overview.png`

## 7. Local Gradio demo

```powershell
.venv\Scripts\python.exe app.py --port 7860
```

Open `http://127.0.0.1:7860`.

- The model selector offers `mini — 5.3M params (default, fast)` and `base — 7.9M params (best held-out loss)`.
- Example prompts are chosen from a dropdown, which fills the question box; then press **Generate answer**.
- Decoding settings (temperature, top-p, top-k, max new tokens, seed) are under **Model and decoding settings**.
- Use `--checkpoint` to change the default checkpoint or set `BASISLLM_CHECKPOINT`.
- `--share` creates a temporary public Gradio link; **not recommended** for this dataset.

The first request loads the checkpoint into GPU memory (if available) or CPU; later requests reuse it.

## 8. Tests, lint and deck

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\ruff.exe check src tests app.py scripts slides
.venv\Scripts\python.exe slides\build_deck.py
```

- Tests use synthetic tiny corpora and tiny models; they need no dataset, checkpoint or GPU.
- CI (`.github/workflows/ci.yml`) runs ruff and pytest on CPU PyTorch.
- `slides/build_deck.py` rebuilds `slides/SAP_Basis_Mini_GPT_PoC.pptx` from `reports/`.

## 9. Useful data inspection commands

```powershell
# Count kept rows per split
Get-Content data\processed\train.jsonl | Measure-Object -Line

# Show first processed example (local only; do not paste raw data into public issues)
Get-Content data\processed\train.jsonl -TotalCount 1
```

## Artifact index

| Path | Committed? | Contents |
|---|---|---|
| `data/raw/` | No | raw parquet (only the header/content shard) |
| `data/processed/` | No | cleaned train/val/test JSONL |
| `checkpoints/` | No | BPE tokenizer + best/latest model checkpoints |
| `runs/` | No | step-level training metrics |
| `reports/*.json` | Yes | data, tokenizer, training, evaluation and summary metrics |
| `reports/figures/*.png` | Yes | charts and demo screenshots |
| `slides/*.pptx` | Yes | final process deck |

## Cleanup / reset

To delete all local data and checkpoints (destructive; only if you intend to rebuild):

```powershell
Remove-Item -Recurse -Force data, checkpoints, runs
```

Then rerun steps 2–6.
