# BasisMini — Building a Small LLM From Scratch on a Single GPU

[![CI](https://github.com/Shally1986/sap-basis-mini-gpt/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Shally1986/sap-basis-mini-gpt/actions/workflows/ci.yml)

> A proof of concept showing that a language model can be built **from first principles, locally**, on a mid-range gaming machine: byte-level BPE tokenizer, decoder-only Transformer, training loop, evaluation and a local chat demo — no pre-trained weights, no `transformers`, no external LLM APIs.

**SAP Basis troubleshooting theme · 8 GB NVIDIA GPU · PyTorch 2.16 + CUDA 13.2 · 5.3M & 7.9M parameter models**

**Repository:** https://github.com/Shally1986/sap-basis-mini-gpt

> ⚠️ **Proof of concept only.** This model is a small research artifact trained on a limited, mixed dataset. Generated answers can be incomplete, repetitive or wrong (including incorrect SAP Note numbers and mixed SAP product guidance). Verify everything against official SAP documentation and your change-control process. Not affiliated with or endorsed by SAP SE.

![BasisMini local demo](reports/figures/demo_screenshot.png)

## Results at a glance

| Model | Layers / width / heads | Params | Best step | Val loss | Val ppl | Test loss | Test ppl | Train time | Peak VRAM |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `mini` | 6 / 256 / 4 | 5.34M | 1,160 | 3.0326 | 20.75 | 2.9215 | 18.57 | 156.2 s | 1,916.6 MB |
| `base` | 4 / 384 / 6 | 7.87M | 1,020 | **3.0155** | **20.40** | **2.9005** | **18.18** | **124.5 s** | 1,491.1 MB |

- Context length 1,024 tokens; byte-level BPE vocabulary 2,048; trained with bf16 autocast on 8 GB NVIDIA GPU.
- Loss on assistant tokens fell from **7.67–7.71 at step 0** (ppl > 2,100) to **~3.0** (ppl ≈ 20) on held-out section groups.
- `base` generalises slightly better; `mini` is the default in the local demo because it is faster and produced slightly more coherent outputs on the hand-picked HANA example prompts. Both are selectable in the app.
- Full curves: `reports/figures/training_curves.png` · comparison: `reports/figures/model_comparison.png` · metrics: `reports/summary.json`.

![Training curves](reports/figures/training_curves.png)

## What was built from scratch

| Component | Implementation |
|---|---|
| **Data pipeline** | Download only the dataset parquet, PII scan/drop, dedupe, length filtering, prompt generation, group-aware splits (`src/basisllm/data_prep.py`) |
| **Tokenizer** | Byte-level BPE trained from scratch (pair counts + inverted index + heap), special chat tokens, encode/decode (`src/basisllm/tokenizer.py`) |
| **Model** | Decoder-only GPT: RoPE, RMSNorm, SwiGLU, causal multi-head self-attention via `F.scaled_dot_product_attention`, tied embeddings, optional KV cache (`src/basisllm/model.py`) |
| **Training loop** | Packed 1,024-token blocks, assistant-token loss mask, AdamW, warmup + cosine schedule, grad clipping, bf16 autocast, early stopping, checkpointing (`src/basisllm/train.py`) |
| **Sampling / evaluation** | Temperature, top-k, top-p, repetition penalty, seeded KV-cache generation, held-out loss/perplexity and sample generation (`src/basisllm/generate.py`, `evaluate.py`) |
| **Demo** | Local Gradio 6 app with model selector, decoding controls, example prompts and honest disclaimer (`app.py`) |
| **Reporting** | matplotlib charts and a reproducible PowerPoint deck (`src/basisllm/reporting.py`, `slides/build_deck.py`) |

**Not used:** Hugging Face `transformers`, `tokenizers`, `accelerate`, `peft`, nanoGPT/nanochat code, pre-trained weights, external model APIs. PyTorch supplies tensors, autograd, basic layers, AdamW and SDPA.

## Data used (and what to know about it)

- **Dataset:** [`orkungedik/SAP-basis-dataset`](https://huggingface.co/datasets/orkungedik/SAP-basis-dataset), revision `e296c1d8…`. Only `data/train-00000-of-00001.parquet` is downloaded (3,931 rows, `header` + `content`, 4.1 MB).
- **Excluded:** the repository's `trans.csv` (~12,500 lines of transaction-code listings with real personal contact details) is **never downloaded**.
- **Cleaning funnel:** 3,931 → **3,456** kept rows; dropped 181 short rows, 121 giant reference-table rows (>12,000 chars), 108 PII/contact rows (91 email, 79 phone matches) and 65 duplicates.
- **Splits:** 2,765 train / 346 validation / 345 test (80% / 10% / 10%) by **whole section groups** (first three numbering levels), so whole sections are held out.
- **Reality check:** the parquet is a **mixed collection of SAP materials** — HANA troubleshooting guide sections alongside SAP BTP/Cloud, S/4HANA security and other guides. It is not a curated SAP Basis troubleshooting corpus; this is the main reason outputs blend topics.

Raw data, processed data, tokenizer files and checkpoints are **kept local and gitignored**. See [`docs/data_card.md`](docs/data_card.md) for the full audit and provenance caveats.

## Quickstart

Everything lives under this workspace (`the repository folder`). Project Python and packages are inside `.venv/`.

```powershell
cd sap-basis-mini-gpt

# 0. (Already set up here) environment verification
.venv\Scripts\python.exe scripts\check_env.py

# 1. Download + clean data into gitignored data/ (re-creates reports/data_stats.json)
.venv\Scripts\python.exe scripts\prepare_data.py

# 2. Train the byte-level BPE tokenizer from scratch
.venv\Scripts\python.exe scripts\build_tokenizer.py --vocab-size 2048 --max-chars 4000000

# 3. Train both models (~2-3 minutes each on 8 GB NVIDIA GPU)
.venv\Scripts\python.exe -m basisllm.train --config configs/mini.yaml
.venv\Scripts\python.exe -m basisllm.train --config configs/base.yaml

# 4. Evaluate on held-out sections
.venv\Scripts\python.exe -m basisllm.evaluate --checkpoint checkpoints/mini/best.pt
.venv\Scripts\python.exe -m basisllm.evaluate --checkpoint checkpoints/base/best.pt

# 5. Regenerate plots / summary
.venv\Scripts\python.exe scripts\make_report.py

# 6. Run the local demo -> http://127.0.0.1:7860
.venv\Scripts\python.exe app.py --port 7860
```

Fresh-machine environment bootstrap (`uv`, PyTorch CUDA, GitHub CLI, repo-local identity) is documented in [`docs/setup.md`](docs/setup.md); a full command-by-command guide is in [`docs/runbook.md`](docs/runbook.md).

## Demo

- URL: `http://127.0.0.1:7860` (local only).
- Features: question box, example-prompt dropdown, model selector (`mini` / `base`), temperature, top-p, top-k, max new tokens, seed, checkpoint metadata, persistent PoC disclaimer.
- The first request loads the checkpoint; later requests are fast on CUDA.
- Decoding settings for the screenshot: `mini`, temperature 0.6, top-p 0.9, top-k 40, seed 42.

The full-page capture is in `reports/figures/demo_full.png`. It shows a plausible-looking HANA System Replication procedure — which includes an **unverified/incorrect `SAP Note 21592` citation**. That is exactly why the demo is labelled a proof of concept.

## Limitations (honest list)

1. **Mixed, noisy corpus.** The dataset blends unrelated SAP guides and repeats section numbers, so prompts can pull in the wrong topic (e.g. BTP steps for a HANA question).
2. **Small models and data.** 5–8M parameters trained on ~2.1M tokens for 128–170 steps/epoch; validation plateaus around loss 3.0 while training loss keeps falling → overfitting and limited fluency.
3. **Not a reliable SAP advisor.** No retrieval, no SAP Note lookup, no fact verification. Numeric references and commands may be wrong.
4. **Single-turn only.** The model has a 1,024-token context and was trained on single-turn prompt/response sections.
5. **Perplexity ≠ expertise.** Test loss measures fit to held-out sections of the same mixed corpus, not correctness on real SAP Basis tasks.
6. **Provenance unresolved.** The dataset is tagged Apache-2.0 by its uploader, but its text appears SAP-derived and included PII rows; do not redistribute raw data or local checkpoints without legal review.

## Repository layout

```text
.
├── app.py                          # local Gradio demo
├── configs/{mini,base}.yaml        # model + training configs
├── data/                           # local only (gitignored)
├── checkpoints/                    # local only (gitignored)
├── runs/                           # local only (gitignored)
├── reports/
│   ├── summary.json                # consolidated results
│   ├── data_stats.json             # audit & cleaning stats
│   ├── tokenizer_stats.json        # token lengths / compression
│   ├── training_{mini,base}.json   # full run summaries & curves data
│   ├── eval_{mini,base}.json       # metrics + generated samples
│   └── figures/                    # charts + demo screenshots
├── docs/
│   ├── architecture.md             # model & pipeline details
│   ├── data_card.md                # dataset audit, PII, provenance
│   ├── model_card.md               # intended use & limitations
│   ├── evaluation.md               # metrics, samples, failure cases
│   ├── setup.md                    # environment & GitHub setup
│   ├── runbook.md                  # reproduce everything
│   └── process_log.md              # chronological build log
├── slides/
│   ├── outline.md                  # slide-by-slide outline
│   ├── build_deck.py               # python-pptx deck generator
│   └── SAP_Basis_Mini_GPT_PoC.pptx # final presentation
├── scripts/                        # check_env, prepare_data, build_tokenizer, make_report
├── src/basisllm/                   # package source
├── tests/                          # 11 fast CPU tests
├── .github/workflows/ci.yml        # ruff + pytest on CPU PyTorch
├── pyproject.toml
├── LICENSE                         # MIT (code and original docs only)
└── README.md
```

## Tests and CI

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\ruff.exe check src tests app.py scripts slides
```

11 tests cover BPE training/round-trip/specials, model shapes/causality/KV-cache equivalence, packed dataset masks and split logic, prompt formatting and demo generation parity. CI runs the same checks on CPU PyTorch (no dataset or GPU needed).

## Documentation

- [Architecture](docs/architecture.md) — pipeline, tokenizer, model, objective, sampling.
- [Data card](docs/data_card.md) — source, audit, PII handling, splits, provenance caveats.
- [Model card](docs/model_card.md) — training config, metrics, intended use, limitations.
- [Evaluation](docs/evaluation.md) — held-out results, sample outputs, failure analysis.
- [Setup](docs/setup.md) and [Runbook](docs/runbook.md) — environment and reproduction.
- [Process log](docs/process_log.md) — chronological engineering record.
- [Presentation](slides/SAP_Basis_Mini_GPT_PoC.pptx) — full process deck (15 slides, speaker notes included).

## Licence and disclaimers

- **Code and original documentation:** MIT (see `LICENSE`).
- **Dataset, local checkpoints and generated outputs:** not covered by the MIT licence and not redistributed here. The source dataset's metadata says Apache-2.0, but the underlying text appears to include SAP documentation and contact data; provenance is unresolved. This project is a local proof of concept, not legal advice.
- **Trademarks:** SAP, SAP Basis, SAP HANA and other SAP product names are trademarks or registered trademarks of SAP SE. This project is not affiliated with, sponsored by or endorsed by SAP SE.
- **No warranty:** outputs may be incorrect; do not use for production SAP administration.
