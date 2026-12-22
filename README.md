# BasisMini — Retrieval-Grounded SAP Basis Helper + From-Scratch Tiny LLM PoC

[![CI](https://github.com/Shally1986/sap-basis-mini-gpt/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Shally1986/sap-basis-mini-gpt/actions/workflows/ci.yml)

**Repository:** https://github.com/Shally1986/sap-basis-mini-gpt · **Public static demo:** https://huggingface.co/spaces/shally1986/sap-basis-mini-gpt-demo ([direct](https://shally1986-sap-basis-mini-gpt-demo.static.hf.space))

> A local proof of concept combining **cited, retrieval-grounded SAP Basis troubleshooting answers** with a **from-scratch tiny GPT** built entirely on a local GPU (byte-level BPE tokenizer, decoder-only Transformer, training loop, sampler and local Gradio demo — no pre-trained LLM weights, no `transformers`, no paid APIs).

**SAP Basis theme · 8 GB NVIDIA GPU · PyTorch 2.16 + CUDA 13.2 · 5.34M & 7.87M parameter tiny LLMs**

> ⚠️ **Proof of concept only.** The primary answer is composed deterministically from original curated Basis cards and/or local dataset excerpts, with citations. It is generic guidance, not a substitute for official SAP documentation, SAP Notes or your change-control process. The separate tiny-LLM box is unverified and never contributes to the grounded answer. Not affiliated with or endorsed by SAP SE.

![BasisMini retrieval-grounded demo](reports/figures/demo_screenshot.png)

## Public-safe artifacts you can use now

| Artifact | Link / path | What it is |
|---|---|---|
| **Static Hugging Face Space** | https://huggingface.co/spaces/shally1986/sap-basis-mini-gpt-demo · direct: https://shally1986-sap-basis-mini-gpt-demo.static.hf.space | Friend-ready, browser-only grounded helper (26 curated cards, JS BM25, cited answers, sources, “No reliable match” fallback). No backend, no dataset excerpts, no LLM weights. Runs free on Static Spaces (Gradio Spaces now require PRO). |
| **Clean public chat model** | `models/clean_mini/best.pt` + `tokenizer.json` · [GitHub Release **v0.3.0**](https://github.com/Shally1986/sap-basis-mini-gpt/releases/tag/v0.3.0) | 5.34M from-scratch chat model trained **only** on the MIT synthetic Q&A (no HF dataset, no v2 weights). Val loss 0.7563 / ppl 2.13. Downloadable from the repo/Release and usable with the chat harness below. |
| **GGUF for llama.cpp** | `models/clean_mini/basis-mini-clean-mini-f16.gguf` (10.76 MB) · Release **v0.3.0** asset | Same clean model exported to llama.cpp's `llama` architecture with tokenizer + chat template embedded; runs on CPU/GPU without Python or PyTorch. Verified against PyTorch in llama.cpp `b13368` (exact tokens + greedy outputs on 4 prompts). |
| **Chat harness** | `python -m basisllm.chat_cli` | Single-shot or interactive chat with the clean model; defaults tailored to the tiny model (temperature 0.3). See [`models/clean_mini/README.md`](models/clean_mini/README.md). |
| **Full local version** | this repository + local dataset/checkpoints | Layout A app (`app.py`), retrieval + local dataset excerpts, v2 mini/base experimental panel, reports, docs, deck. |

```powershell
# chat with the clean public model (already committed in this repo)
.venv\Scripts\python.exe -m basisllm.chat_cli
.venv\Scripts\python.exe -m basisllm.chat_cli --question "SM59 RFC connection test fails after a password change"

# or run the GGUF in llama.cpp (no Python/PyTorch needed)
llama-cli -m models\clean_mini\basis-mini-clean-mini-f16.gguf -st --temp 0.3 --top-p 0.9 --top-k 40 -n 220 -s 42
```

The GGUF uses llama.cpp's `llama` graph with adjacent-pair RoPE, tied embeddings and an embedded chat template; re-export it with `.venv\Scripts\python.exe scripts\export_gguf.py` (`gguf` is in `[dev]`/`[gguf]`). Details and validation: [`models/clean_mini/README.md`](models/clean_mini/README.md) and `reports/gguf_validation.json`.

> The clean chat model is a small synthetic-Q&A PoC: it can confuse neighbouring card topics, so keep temperature ~0.2–0.4 and treat answers as unverified. For trustworthy cited answers use the grounded helper / static Space. The v2 checkpoints trained on the local dataset are **not** published.

## What changed in v2 (and why)

- **v1** trained the tiny GPT on 3,456 cleaned dataset sections (length cap 12k chars, tokenizer on 4M chars). Its free-form replies were often wrong, mixed SAP topics, or repeated phrases.
- **v2 — combined approach (current):**
  1. **Retrieval-grounded helper (primary answer path):** BM25 retrieval over **26 original curated SAP Basis troubleshooting cards** plus **3,577 cleaned local dataset sections**, a deterministic answer composer with citations, and a strict **“No reliable match”** fallback. No LLM-generated facts.
  2. **Full-data + synthetic retrain of the tiny LLM (experimental panel):** removed the 12k cap (all kept sections), tokenizer trained on **100% of training text** (10.6M chars, no cap), added **2,000 synthetic Q&A pairs** derived only from the curated cards (1,012 procedural + 988 from three zero-cost OpenCode Go models), and retrained both `mini` and `base`.
  3. **Demo layout A:** grounded, cited answer + sources first; the from-scratch tiny-LLM note lives in a separate, clearly labelled experimental accordion and is never mixed into the main answer.

## Results at a glance

### 1. Retrieval-grounded helper (primary)

Evaluated on 58 expert-style questions: 52 curated-card cases (two phrasings per card) + 6 out-of-scope questions.

| Metric | Result |
|---|---:|
| Curated Top-1 accuracy | **100%** (52/52) |
| Curated Top-3 accuracy | **100%** (52/52) |
| Curated MRR | **1.000** |
| Grounded answer accuracy (primary citation correct) | **100%** (52/52) |
| Out-of-scope “no reliable match” rate | **100%** (6/6) |
| Knowledge base indexed | 26 curated cards + 3,577 local dataset sections |
| Index build / mean answer time | ~2.3 s / ~15 ms |

The evaluation is in-house and tuning used realistic phrasing examples; it is a regression suite for this proof of concept, not an external benchmark. Full results: `reports/retrieval_eval.json`.

### 2. From-scratch tiny LLM (experimental, v2)

Training data v2: **4,554 train examples** = 2,861 real dataset sections + 1,693 synthetic Q&A; 3.16M tokens/epoch equivalent, 3,088 packed blocks.

| Model | Params | Best step | Val loss / ppl (real v2 val) | Test loss / ppl (real v2 test) | Synthetic Q&A unseen-card ppl | Train time | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|
| `mini` | 5.34M | 1,380 | **3.1096 / 22.41** | **3.0047 / 20.18** | 44.00 | 192.5 s | 1,919.6 MB |
| `base` | 7.87M | 1,300 | 3.1243 / 22.74 | 3.0211 / 20.51 | **40.72** | **157.0 s** | 1,494.2 MB |

- v1 comparison (not apples-to-apples): `mini` val/test ppl 20.75/18.57, `base` 20.40/18.18 on the smaller capped split; v2 validation/test include the giant reference-table sections and use new splits, so perplexity is higher. v1 reports are preserved in `reports/v1/`.
- The tiny LLM still struggles on Q&A for the 4 cards it never saw synthetically (~41–44 ppl; sample answers often pick the wrong card topic). That is exactly why the grounded retrieval path is the primary answer.
- Combined chart: `reports/figures/results_overview.png` · training curves: `reports/figures/training_curves.png` · real-section comparison: `reports/figures/model_comparison.png`.

![Combined results overview](reports/figures/results_overview.png)

## How the grounded answer works

1. **Retrieve:** BM25 over two separate indexes (26 curated cards + cleaned local dataset sections). Curated cards are weighted on title, keywords, tcodes and question examples.
2. **Compose (deterministic):**
   - If a curated card passes the calibrated confidence threshold, render its summary, likely causes, checks, next steps, cautions, escalation criteria, tcodes and citations (`[KB-13]`). Related curated cards and strongly matching local-dataset excerpts (`[DS:row_00047]`, dataset excerpts only, clearly attributed) can be appended.
   - If no curated card passes, a strongly matching local dataset section may be shown as a labelled **extractive excerpt** (never generated text).
   - Otherwise return **“No reliable match in the local knowledge base”** and list closest low-confidence topics — no guessing.
3. **Sources:** every grounded answer lists the retrieved sources with scores, coverage and excerpts.
4. **Tiny LLM (optional):** the experimental panel generates its own unverified note from the same question; it is not retrieved, not fact-checked and never part of the grounded answer.

Example: *“My background job was cancelled in SM37. What should I check first?”* → `[KB-13] Background job cancelled in SM37` with SM37 job log/spool, ST22/SM21, variant/user/file/RFC/DB checks, cautions (don’t rerun blindly, don’t grant SAP_ALL), escalation and tcodes.

## Data

### Real dataset (local only)

- Source: [`orkungedik/SAP-basis-dataset`](https://huggingface.co/datasets/orkungedik/SAP-basis-dataset), revision `e296c1d8…`. Only `data/train-00000-of-00001.parquet` is downloaded (3,931 rows, `header` + `content`, 4.1 MB).
- **Excluded:** `trans.csv` (~12,500 lines with unrelated transaction-code listings and real personal contact details) is never downloaded.
- **Cleaning funnel v2:** 3,931 → **3,577** kept; dropped 181 short (<80 chars), 108 PII/contact rows (91 email, 79 phone matches), 65 duplicates. **No length cap** — 121 rows are >12k chars, 32 >24k chars, max 264,923 chars (11.62M response chars total).
- **Splits v2:** 2,861 train / 358 validation / 358 test (80/10/10 by whole section groups).
- **Reality check:** the parquet is a mixed SAP corpus (HANA troubleshooting, SAP BTP/Cloud, S/4HANA security, other guides). That is why curated cards drive the grounded answers and dataset sections are a supplementary source.
- Raw and processed data, tokenizer artifacts and checkpoints are **local and gitignored**; see [`docs/data_card.md`](docs/data_card.md).

### Synthetic Q&A (committed, public-safe)

- **2,000 pairs** derived only from the 26 original MIT-licensed curated cards:
  - **1,012 procedural** (templates + deterministic answer renderings);
  - **988 external** from three zero-cost OpenCode Go models: `subq-savant-1.4-free` (336), `beam-contributor` (329), `iceman-contributor-free` (323).
- **1,693 train pairs** (22 cards) and **307 test pairs** from **4 held-out cards** (`spool-printing-failure`, `transport-import-failure`, `hana-system-replication`, `authorization-failures`) — no holdout card leaks into synthetic training.
- All 2,000 questions unique; **0 SAP Note mentions**; external pairs validated for allowed tcodes only, no SAP Note numbers, no meta refusals, length and card-content overlap. Only 15 external candidates were rejected (off-topic/meta/duplicate).
- Files: `knowledge/synthetic/{train.jsonl,test_unseen_cards.jsonl,manifest.json}`, generator `scripts/generate_synthetic.py`, KB `knowledge/basis_kb.yaml`.

## Curated knowledge base

26 original cards across: system availability & startup; database connectivity; performance/workload; diagnostics & logs; background jobs; output & spool; transports; interfaces & RFC; users & security; SAP HANA; support evidence. Each card has summary, likely causes, checks, next steps, cautions, escalation criteria, tcodes and question examples. No SAP documentation text is copied and no SAP Note numbers are used. The retrieval evaluation set (52 curated + 6 out-of-scope questions) is in `knowledge/retrieval_eval.yaml`.

## Quickstart

Everything lives under `the repository folder`; project Python/packages are in `.venv/`.

```powershell
cd sap-basis-mini-gpt

# 0. Environment check
.venv\Scripts\python.exe scripts\check_env.py

# 1. Download + clean full dataset (no length cap) -> data/processed
.venv\Scripts\python.exe scripts\prepare_data.py

# 2. Build v2 training files: real train + synthetic train -> data/training
.venv\Scripts\python.exe scripts\prepare_training_v2.py

# 3. Tokenizer on 100% of v2 training text (no cap)
.venv\Scripts\python.exe scripts\build_tokenizer.py

# 4. Train both tiny LLMs on the 8 GB NVIDIA GPU (v2 splits + synthetic Q&A)
.venv\Scripts\python.exe -m basisllm.train --config configs\mini.yaml
.venv\Scripts\python.exe -m basisllm.train --config configs\base.yaml

# 5. Evaluate tiny LLMs: real held-out sections + synthetic unseen-card Q&A
.venv\Scripts\python.exe -m basisllm.evaluate --checkpoint checkpoints\mini\best.pt --samples 2
.venv\Scripts\python.exe -m basisllm.evaluate --checkpoint checkpoints\base\best.pt --samples 2
.venv\Scripts\python.exe -m basisllm.evaluate --checkpoint checkpoints\mini\best.pt --data-dir data\training_synth_eval --splits test --samples 2 --out reports\eval_synth_mini.json
.venv\Scripts\python.exe -m basisllm.evaluate --checkpoint checkpoints\base\best.pt --data-dir data\training_synth_eval --splits test --samples 2 --out reports\eval_synth_base.json

# 6. Regenerate synthetic Q&A (optional; uses zero-cost OpenCode Go models, ~19 min at 6 workers; outputs already committed)
.venv\Scripts\python.exe scripts\generate_synthetic.py

# 7. Retrieval evaluation + charts/report summary
.venv\Scripts\python.exe scripts\evaluate_retrieval.py
.venv\Scripts\python.exe scripts\make_report.py

# 8. Local combined demo -> http://127.0.0.1:7860
.venv\Scripts\python.exe app.py --port 7860

# 9. CLI grounded query without the UI
.venv\Scripts\python.exe -m basisllm.retrieval "Transport import in STMS fails with return code 8"
```

Environment bootstrap is in [`docs/setup.md`](docs/setup.md); full reproduction notes are in [`docs/runbook.md`](docs/runbook.md).

## Demo (Layout A) and public deployment

- **Local full demo:** `http://127.0.0.1:7860` (`python app.py --port 7860`).
  - Top: question box + example dropdown → **Get grounded answer** → cited answer card, confidence/status line, and **Retrieved sources** panel.
  - Bottom accordion: **Experimental: from-scratch tiny LLM note (unverified — not used in the grounded answer)** with `mini v2` / `base v2` selector, sampling controls and separate output.
  - Screenshots: `reports/figures/demo_screenshot.png` and `reports/figures/demo_sources.png`.
- **Public static Space (free):** https://huggingface.co/spaces/shally1986/sap-basis-mini-gpt-demo — pure HTML/CSS/JS, curated cards only, runs entirely in the visitor’s browser. Source files: `spaces/hf_space/`; deployment details: [`docs/deployment.md`](docs/deployment.md).
- **Clean chat model harness:** `.venv\Scripts\python.exe -m basisllm.chat_cli` (model card + usage: [`models/clean_mini/README.md`](models/clean_mini/README.md)).

![Retrieved sources panel](reports/figures/demo_sources.png)

## Limitations (honest list)

1. **Curated KB coverage is limited to 26 cards** — generic, original guidance; broader questions may hit “No reliable match” or a labelled local-dataset excerpt only. 52/52 retrieval accuracy is on an in-house suite, not an external benchmark.
2. **Local dataset is mixed/noisy** — HANA troubleshooting alongside SAP BTP/Cloud, S/4HANA security and huge reference tables; provenance/licence remains unresolved (do not redistribute raw data or checkpoints).
3. **Tiny LLM remains weak** — v2 validation/test ppl ~20–23 on real sections; unseen-card synthetic Q&A ppl ~41–44 with frequent wrong-card answers. It is an engineering PoC, not a knowledge source.
4. **Synthetic data is derived only from 26 cards** — it teaches Q&A style, not new facts; generated questions may be repetitive or template-like.
5. **External generation depends on free quotas** — OpenCode’s free endpoint hit its workspace limit; the final run used zero-cost OpenCode Go models (`beam-contributor` is region/time limited and verified $0/1M).
6. **No SAP Note lookup, no live system access, no ticket context** — always verify against official documentation and change control.

## Repository layout

```text
.
├── app.py                              # local combined demo (Layout A)
├── configs/{mini,base}.yaml            # v2 training configs (data/training)
├── knowledge/
│   ├── basis_kb.yaml                   # 26 original curated Basis cards (MIT)
│   ├── retrieval_eval.yaml             # 52 curated + 6 out-of-scope eval questions
│   └── synthetic/                      # 2,000 synthetic Q&A + manifest
├── models/clean_mini/                  # clean public chat model (best.pt, tokenizer, F16 GGUF + model card)
├── spaces/hf_space/                    # public-safe static HF Space (HTML/CSS/JS, kb_data.js)
├── data/ · checkpoints/ · runs/        # local only (gitignored except clean model file)
├── reports/
│   ├── summary.json · retrieval_eval.json · training_data_v2.json
│   ├── data_stats.json · tokenizer_stats.json
│   ├── training_{mini,base,clean_mini}.json · eval_{mini,base,clean_mini}.json · eval_synth_{mini,base}.json
│   ├── clean_model_data.json · gguf_validation.json
│   ├── figures/                        # charts + v2 demo screenshots + results_overview.png
│   └── v1/                             # preserved v1 reports/charts/screenshots
├── docs/                               # architecture, cards, evaluation, deployment, setup, runbook, process log
├── slides/                             # outline, build_deck.py, final 19-slide PPTX
├── scripts/                            # data prep, tokenizer, synthetic, retrieval eval, clean model training,
│                                       # sync_public_space, export_gguf, reports
├── src/basisllm/                       # tokenizer, retrieval, model, train, generate, chat_cli, evaluate, reporting
├── tests/                              # 23 tests: tokenizer, model, data, retrieval, synthetic, clean model, GGUF, public Space (Node parity)
└── .github/workflows/ci.yml            # ruff (incl. spaces/hf_space) + pytest on CPU PyTorch
```

## Tests and CI

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\ruff.exe check src tests app.py scripts slides spaces\hf_space
```

23 tests cover BPE training/round-trip/specials, model shapes/causality/KV-cache parity, packed dataset masks/splits, curated KB schema safety, retrieval ranking/fallback/extractive dataset answers, synthetic dataset integrity/holdout isolation, clean public model checksum/load/generation, GGUF metadata/tensor parity with PyTorch + byte-identical re-export, static Space boundary + JS parity (52/52 + 6/6), and generation parity. CI runs ruff + pytest on CPU PyTorch without the local dataset, GPU or llama.cpp binary.

## Documentation

- [Architecture](docs/architecture.md) — combined design, tokenizer, model, retrieval, grounded composer, synthetic pipeline.
- [Data card](docs/data_card.md) — real dataset audit v2 (no cap), PII handling, synthetic data provenance & validation.
- [Model card](docs/model_card.md) — tiny LLM v2 training, metrics, intended use, limitations; role in combined demo.
- [Evaluation](docs/evaluation.md) — retrieval evaluation, tiny LLM v2 metrics (v1 vs v2, unseen-card synthetic), samples and failure analysis.
- [Deployment](docs/deployment.md) — public-safe static Hugging Face Space + downloadable clean chat model/harness + GGUF/llama.cpp.
- [Clean model card](models/clean_mini/README.md) — public 5.34M chat model, GGUF/llama.cpp usage, chat template, limitations.
- [Setup](docs/setup.md) · [Runbook](docs/runbook.md) · [Process log](docs/process_log.md)
- [Presentation](slides/SAP_Basis_Mini_GPT_PoC.pptx) — full 19-slide process deck with speaker notes.

## Licence and disclaimers

- **Code, curated cards and synthetic Q&A:** MIT (see `LICENSE`). Synthetic Q&A is derived only from the MIT-licensed curated cards.
- **Dataset, local checkpoints and generated outputs derived from the dataset:** not covered by MIT and not redistributed. The dataset metadata says Apache-2.0, but the underlying text appears SAP-derived with contact data; provenance is unresolved. This is a local proof of concept, not legal advice.
- **Trademarks:** SAP, SAP Basis, SAP HANA and other SAP product names are trademarks or registered trademarks of SAP SE. This project is not affiliated with, sponsored by or endorsed by SAP SE.
- **No warranty:** outputs may be incomplete or incorrect; do not use for production SAP administration.
