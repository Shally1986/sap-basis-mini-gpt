# Process Log

Date: 2026-12-22 · Hardware: single 8 GB NVIDIA GPU

## 1. Discovery and planning

- Checked the local hardware and tooling (8 GB NVIDIA GPU available); workspace empty.
- Initially considered a from-scratch tiny GPT on TinyStories, then a curated/synthetic SAP Basis corpus, then the user asked to use `orkungedik/SAP-basis-dataset` from Hugging Face as the PoC dataset.
- Inspected the dataset live: current revision exposes **3,931 rows / `header` + `content`**, ~4.1 MB parquet, not the 771-row Q&A shape shown in older search snippets. Found `trans.csv` contains transaction-code listings plus real contact details → excluded from downloads.
- Auditor also found the parquet has PII/contact rows and is a mixed SAP corpus (HANA troubleshooting, BTP/Cloud, S/4HANA security, etc.). Decided: local-only raw data/checkpoints, public repo code/docs-only, no public HF deployment in this pass.

## 2. Environment setup

- Installed GitHub CLI via winget: `GitHub.cli 2.108.0`.
- Created workspace-local Python environment:
  - `UV_PYTHON_INSTALL_DIR=<workspace>\.python`, `UV_CACHE_DIR=<workspace>\.cache\uv`.
  - `uv python install 3.12` → CPython 3.12.15 in `.python/`.
  - `uv venv --python 3.12 .venv`.
- PyTorch install: first background `uv pip install torch --torch-backend=auto` downloaded 24 packages for 23+ minutes and failed with a file-lock error on `nvidia_cublas`; a re-run reused cache and installed `torch 2.16.0+cu132` with CUDA 13.x runtime wheels.
- Installed project with `uv pip install -e .[dev]` (after adding a placeholder README required by hatchling): gradio 6.34.0, pandas 3.1.2, pyarrow 27.0.0, matplotlib 3.11.2, python-pptx 1.0.2, ruff 0.17.8, pytest 9.2.0.
- `scripts/check_env.py`: CUDA available, 8 GB NVIDIA GPU, 8.0 GB VRAM, bf16 matmul OK.
- Wrote initial package, tests, configs, CI. Fixed one tokenizer test (special-token list for a tiny constructed tokenizer) and two ruff findings; `pytest` 11 passed.

## 3. Data preparation iterations

**v1 cleaning/splitting:**

- Downloaded parquet to `data/raw/sap_basis_train.parquet` (4,100,941 bytes; SHA-256 `30f982a3…`).
- Initial grouping by top-level chapter produced a skewed split (train 46%, val 33%, test 21%) because a few chapters dominate.
- PII scan flagged 108 rows; inspection showed genuine contact lists in parquet (emails/phones) plus ~17 technical false positives from phone-shaped strings. Dropping all flagged rows is safe/conservative.
- Dataset length stats: max content 264,947 chars; p95 9,770 → a few giant reference-table rows dominated.

**v2 cleaning/splitting (final):**

- Group by first three numeric heading components (`3.1.5`) or `misc` → 538 groups; greedy deficit-based assignment by group size.
- Drop bodies > 12,000 chars, PII rows, <80 chars, duplicates.
- Final: 3,931 → 3,456 kept. Drops: 181 short, 121 too long, 108 PII (91 email, 79 phone), 65 duplicate.
- Splits: train 2,765 / val 346 / test 345 (80.0% / 10.0% / 10.0%); groups 214 / 162 / 161.
- Updated unit test for new group key; `pytest` and ruff green.

## 4. Tokenizer

- `scripts/build_tokenizer.py --vocab-size 2048 --max-chars 4000000`: byte-level BPE from scratch, 1,787 merges, trained in **5.5 s**.
- Compression 3.165–3.199 chars/token; token stats: train mean 754.3 (p95 2,008), val mean 774.3, test mean 834.0; max 4,383 tokens.
- 11 tests green including round-trip, Unicode, special tokens, compression and save/load.

## 5. Training

- `mini` (6 layers, d=256, 4 heads, MLP 704, vocab 2048, context 1024): 5,344,512 params (5.34M). 1,280 steps planned (10 epochs × 128 steps), batch 16, bf16. Val loss 7.6699 → **3.0326** (ppl 20.75) at step 1,160; ran all 1,280 steps; **156.2 s**; avg 134,261 tokens/s; peak VRAM 1,916.6 MB.
- `base` (4 layers, d=384, 6 heads, MLP 1024): 7,867,776 params (7.87M). 1,700 steps planned (10 epochs × 170), batch 12, bf16. Val loss 7.7087 → **3.0155** (ppl 20.40) at step 1,020; early stop at step 1,110 (epoch 7); **124.5 s**; avg 109,531 tokens/s; peak VRAM 1,491.1 MB.
- Both runs show training loss falling to ~1.6–2.0 while validation plateaus near 3.0 (overfitting, limited data).

## 6. Evaluation and reporting

- `basisllm.evaluate`:
  - mini: val loss 3.0326 / ppl 20.75; test loss 2.9215 / ppl 18.57.
  - base: val loss 3.0155 / ppl 20.40; test loss 2.9005 / ppl 18.18.
- `scripts/make_report.py` produced `reports/summary.json` and three figures (`training_curves.png`, `model_comparison.png`, `data_overview.png`).
- Qualitative sampling showed SAP-shaped but often incoherent answers; base has lower loss, mini produced slightly more coherent answers on hand-picked HANA prompts and was kept as demo default.

## 7. Local demo

- Built Gradio 6 app (`app.py`): custom hero/disclaimer, question box, example dropdown, model selector (mini/base), decoding sliders, markdown answer panel with card styling, status line, about section.
- First demo run failed when clicking Gradio `Examples` (empty question reached backend) and the disclaimer text had poor contrast on dark theme. Replaced `Examples` with a dropdown-change handler that fills the text box; added explicit CSS colours. Example selection takes ~2–3 s to propagate in Gradio 6, then generation works.
- Captured viewport and zoomed screenshots; saved `reports/figures/demo_screenshot.png` and `reports/figures/demo_full.png` (cropped/upscaled from browser capture; prompt "How do I handle HANA System Replication?", mini checkpoint). Noted hallucinated `SAP Note 21592` as a limitation example.

## 8. Documentation and deck

- Wrote README, setup, data card, architecture, evaluation, model card, runbook, process log, slide outline and `slides/build_deck.py`.
- Generated `slides/SAP_Basis_Mini_GPT_PoC.pptx` via python-pptx using live report values, figures and demo screenshots.

## 9. GitHub and CI

- GitHub CLI commands were authenticated outside the repository; no token was printed, logged or committed.
- Configured repo-local Git identity: `Shally1986 <136083751+Shally1986@users.noreply.github.com>`.
- Created public repository **https://github.com/Shally1986/sap-basis-mini-gpt** with description and topics (`llm`, `from-scratch`, `pytorch`, `transformer`, `bpe-tokenizer`, `gpt`, `sap-basis`, `proof-of-concept`, `local-llm`, `gradio`).
- Pushed `main` with five logical commits:
  1. `97ad05b` chore: bootstrap project, tooling, and licence
  2. `c8355ba` feat: add data preparation, PII filtering, and from-scratch BPE tokenizer
  3. `0671cd5` feat: implement GPT, training loop, sampler, evaluation, and demo
  4. `31956d1` docs: add reports, charts, demo screenshots, and project documentation
  5. `2c5f7cd` docs: add process deck generator and final presentation
- GitHub Actions CI run `51028736083` passed in ~50 s: checkout, CPU PyTorch install, project install, `ruff check`, and 11 pytest tests. (Only annotation: Node.js 20 deprecation warning for the pinned action versions.)
- Follow-up docs commit records the published URL, CI badge and these details.
