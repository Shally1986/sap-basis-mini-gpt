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
- Follow-up docs commit records the published URL, CI badge and these details (commit `23d3cb1`; second CI run also passed).

## 10. v2 pivot — user feedback and combined approach

- User (a Basis expert) tested both tiny models and reported that replies were not correct. Root causes acknowledged: mixed/noisy dataset, tiny models trained mostly on document chunks, no retrieval, heading-derived prompts rather than real Q&A.
- Options discussed: (1) retrieval-grounded local assistant with curated KB + tiny LLM as separate experimental panel; (2) later, a pretrained open model + RAG. User chose **option 1 now**, **layout A** (grounded answer first, separate tiny-LLM box), **2,000 synthetic pairs**, **agent-generated + OpenCode free models**, and left extra topic constraints open.
- User also confirmed removing the 12k cap (all rows) and training the tokenizer on 100% of text; this was folded into the v2 LLM retrain.

## 11. v2 retrieval-grounded helper

- Wrote `knowledge/basis_kb.yaml`: 26 original Basis troubleshooting cards (availability/startup, DB connectivity, performance, diagnostics, jobs, spool, transports, RFC/IDoc, users/security, HANA, support evidence). No SAP Note numbers; tests enforce schema/no-note rule.
- Implemented `src/basisllm/retrieval.py`: pure-Python BM25 with separate curated and dataset indexes, field weighting (title/keywords/tcodes/question examples), calibrated confidence thresholds, deterministic composer, cited sources renderer, low-confidence fallback, extractive dataset-only answers with partial-coverage warning, CLI.
- Supporting dataset excerpts tightened after review: a first version appended Cloud Foundry “background job” rows to an SM37 answer. Added title-overlap/coverage rule (coverage ≥0.75 or ≥0.6 with ≥2 title terms) so irrelevant rows are excluded; dataset-only answers require coverage ≥0.67 and ≥2 matched terms (rejects “capital of France” false positive).
- Added `knowledge/retrieval_eval.yaml`: 52 curated questions (2/card) + 6 out-of-scope questions. Initial run: top-1 90.4%, grounded-answer acc 90.4%, OOS 83.3%. Fixed five genuine ranking failures by adding realistic phrasing examples/keywords to affected cards, removing generic filler words from retrieval tokens, and requiring ≥2 matched terms/coverage 0.67 for dataset-only answers. Final: **top-1 100%, top-3 100%, MRR 1.000, grounded-answer accuracy 100%, OOS no-match 100%** (58 cases; in-house regression suite).
- Tests added: `tests/test_retrieval.py` (KB schema/no SAP Notes, expected card hits, off-topic fallback, dataset-only extractive answer with citations, snippet extraction).

## 12. v2 synthetic Q&A (2,000 pairs)

- Implemented `scripts/generate_synthetic.py`: procedural generator (question templates/prefixed examples/cause/tcode/category variants + four deterministic answer styles) and external generator using local `opencode-cli.exe run --model ... --format json --archived` with strict card-only prompts and validation.
- Validation: no SAP Notes, allowed tcodes only, no meta/refusal text, length bounds, question/card overlap, answer/card token overlap ≥0.22, unique questions. 4 holdout cards (`spool-printing-failure`, `transport-import-failure`, `hana-system-replication`, `authorization-failures`) excluded from synthetic training and used only for unseen-card LLM eval.
- Free-model incident: an early full run with `opencode/*-free` models (deepseek/muse/hy4) hit the workspace free usage limit after ~1 minute of 8-worker calls (HTTP 429, retryAfter ~70 min); only 224 external pairs succeeded and the run topped up procedurally (not used). Switched to zero-cost **OpenCode Go** models: `opencode-go/subq-savant-1.4-free`, `opencode-go/iceman-contributor-free`, `opencode-go/beam-contributor`. Verified all three at $0/1M input/output/cache via `tools.opencode.models` and OpenCode docs; user explicitly asked to confirm Beam Contributor is free (confirmed: $0/1M, limited time/region).
- Final generation with fresh cache: 130 calls (5/card × 12 pairs requested), 6 workers, ~19 min; **2,000 total = 1,012 procedural + 988 external** (336 subq-savant, 329 beam-contributor, 323 iceman). 15 external candidates rejected (10 off-topic, 2 meta, 3 duplicate); quotas met for every card. 1,693 train / 307 unseen-card test pairs; 2,000 unique normalized questions; 0 SAP Note mentions.
- Committed: `knowledge/synthetic/{train.jsonl,test_unseen_cards.jsonl,manifest.json}` + `tests/test_synthetic.py`; raw cache kept local/gitignored.

## 13. v2 full-data retrain + combined demo + reports

- Preserved v1: copied reports/charts/screenshots to `reports/v1/`; moved v1 tokenizer and checkpoints to `checkpoints/v1/`.
- Data v2: removed 12k cap → 3,577 kept rows (181 short, 108 PII, 65 dup dropped); splits 2,861/358/358; chars 11.62M (121 rows >12k, 32 >24k, max 264,923). Wrote `scripts/prepare_training_v2.py`: 4,554 train examples (2,861 real + 1,693 synthetic), 358 val/test real, 307 synthetic unseen-card eval.
- Tokenizer v2: trained from scratch on **100% of 10,601,005 characters** (no cap), 10.0 s, vocab 2,048, 1,787 merges.
- Tiny LLM v2 training:
  - `mini`: 1,930 planned steps; best step 1,380 (epoch 8), val loss 3.1096 / ppl 22.41; early stop at step 1,620; 192.5 s; 26.54M tokens seen; 137,858 tok/s; peak VRAM 1,919.6 MB.
  - `base`: 2,580 planned; best step 1,300 (epoch 6), val loss 3.1243 / ppl 22.74; early stop at step 1,500; 157.0 s; 18.43M tokens; 117,374 tok/s; peak 1,494.2 MB.
- Evaluations v2:
  - real test: mini loss 3.0047 / ppl 20.18; base 3.0211 / ppl 20.51.
  - synthetic unseen-card Q&A: mini loss 3.7842 / ppl 44.00; base 3.7066 / ppl 40.72; samples show wrong-card/topic answers on unseen cards (why retrieval remains primary).
  - v1 reference: mini val/test 3.0326/2.9215 (ppl 20.75/18.57); base 3.0155/2.9005 (ppl 20.40/18.18) on smaller capped split — not directly comparable.
- Reporting: rewrote `src/basisllm/reporting.py` for v2 + v1 archive + synthetic eval + retrieval metrics → `reports/summary.json`, `training_curves.png`, `model_comparison.png`, `data_overview.png`, `results_overview.png`.
- Demo (`app.py`) rewritten as layout A: primary retrieval-grounded answer + status + sources; example dropdown; separate accordion for tiny-LLM v2 note marked unverified; verified in browser (SM37 question → KB-13 answer with SM37/ST22/SM21 checks + sources; tiny panel generated separately). Screenshots saved to `reports/figures/demo_screenshot.png` and `demo_sources.png`; v1 screenshots archived in `reports/v1/`.
- Tests: 17 passing (`test_retrieval.py`, `test_synthetic.py` added); ruff clean.
- Docs and deck updated for v2 (README, data/model cards, architecture, evaluation, setup, runbook, this log, slides; deck grew to 19 slides and was rendered/visually checked with PowerPoint).
- v2 commits pushed to `main`:
  1. `c831100` feat: add curated Basis knowledge base, retrieval helper, and retrieval eval
  2. `94cf235` feat: add validated synthetic Q&A dataset and generator
  3. `cece162` feat: retrain tiny LLMs on full data + synthetic Q&A; add v2 reports
  4. `6356f9b` feat: rebuild local demo as Layout A (grounded answer + tiny LLM panel)
  5. `996066d` docs: update documentation and process deck for v2 combined approach
- GitHub Actions CI run **51048763996** passed in **49 s** (checkout, CPU PyTorch, project install, ruff, 17 pytest tests). Only annotation: Node.js 20 deprecation warning for pinned action versions. Repo: https://github.com/Shally1986/sap-basis-mini-gpt
- A follow-up docs commit records these v2 publication/CI details (commit `4c71c01`; CI run 51049028159 passed in 56 s).

## 14. Public hosting (static Hugging Face Space)

- User asked how a friend could test the app; chose clean HF Spaces deployment (option 2).
- Built a public-safe Space variant first as Gradio (only 26 MIT curated cards, no dataset excerpts, no v2 dataset-trained weights). Local Gradio prototype verified (SM37 → KB-13) on port 7861.
- Hugging Face device login via `hf auth login` succeeded as **shally1986** (token stored in user cache, outside repo).
- **Blocker:** `hf repos create ... --type space --sdk gradio --public --flavor cpu-basic` returned **HTTP 402 Payment Required** — HF now requires PRO for Gradio/Docker Spaces on free `cpu-basic`; only **Static Spaces** are free for everyone.
- Pivoted to a fully client-side **Static Space**: `spaces/hf_space/{index.html,styles.css,app.js,grounding.js,kb_data.js,basis_kb.yaml,README.md}`. JS BM25 + deterministic composer mirroring curated-only Python retrieval; small safe markdown renderer; no backend, no PyTorch, no external CDNs, no network calls after load.
- `scripts/sync_public_space.py` copies the KB and generates `kb_data.js`; `tests/test_public_space.py` enforces public-safe boundaries and runs a Node parity test (`tests/check_public_space.cjs`) → **52/52 curated + 6/6 out-of-scope**.
- Static Space created and uploaded: **https://huggingface.co/spaces/shally1986/sap-basis-mini-gpt-demo** (direct: https://shally1986-sap-basis-mini-gpt-demo.static.hf.space), stage RUNNING; live page tested in browser: SM37 example → KB-13 answer + sources, status “26 curated cards (public-safe mode, runs in your browser)”.
- Note: because it is static, the **experimental tiny LLM does not run in the free public Space**. It still works in the local full app.

## 15. Clean downloadable chat model + harness (public-safe)

- User wanted the model file uploaded to GitHub, downloadable, and usable in a chat harness. The v2 checkpoints (trained on local HF dataset text) were **not** published due to unresolved provenance.
- Instead trained a fresh **clean_mini** 5.34M model using **only** the MIT synthetic Q&A (2,000 pairs, all 26 cards): stratified 1,792 train / 208 val; fresh BPE tokenizer trained only on 2,033,852 clean synthetic training chars (vocab 2,048, 1,787 merges); context 1,024; 6 layers × 256; batch 8; 1,092 planned steps.
- Result: best step 570, val loss **0.7563**, val ppl **2.13**; 75.4 s; peak VRAM 975.9 MB; early stop. Checkpoint `models/clean_mini/best.pt` 23,493,304 bytes, SHA-256 `cec71ebbdda5c31fe1c54740f7fca06d263b4cf3a8dab0e07139ed090fe6b413`; tokenizer `models/clean_mini/tokenizer.json`.
- Fixed two small code issues found while building: `train.py` SameFileError when tokenizer already in out_dir (now skip copy when same path); `evaluate.py` sample source falls back to requested split if no `test.jsonl` (clean data has only val).
- Added chat harness `src/basisllm/chat_cli.py` (`--question` single-shot or interactive loop). Default temperature tuned to **0.3** after observing that 0.6 can drift from “job cancelled” to neighbouring “job stays scheduled”; 0.0–0.4 returns the correct cancellation checks. SM59 prompt produced a coherent RFC checklist.
- Tests added: `tests/test_clean_model.py` (checksum/load/param count/CPU generation), clean model README with usage/template/limitations. Clean model + tokenizer committed (`.gitignore` exception `!models/clean_mini/best.pt`), plus GitHub Release `v0.3.0` assets.
- README/docs/deck updated with live Space link, clean model download/harness, tests count 20, CI lint includes `spaces/hf_space`.
- Published commits pushed to `main`:
  1. `1618e9f` feat: add public-safe static Hugging Face Space and deployment checks
  2. `ab0585a` feat: add clean public synthetic-only chat model and CLI harness
  3. `a20144b` docs: document public Space, clean chat model, and update deck
- GitHub Actions CI run **51056945955** passed in **64 s** (20 tests including clean-model CPU load/generation and Node JS parity for the static Space; lint + ruff).
- GitHub Release **v0.3.0** created: https://github.com/Shally1986/sap-basis-mini-gpt/releases/tag/v0.3.0 with assets `best.pt` (23,493,304 bytes; SHA-256 digest matches `cec71ebb…`) and `tokenizer.json` (58,901 bytes).
- Live static Space verified: https://huggingface.co/spaces/shally1986/sap-basis-mini-gpt-demo · direct https://shally1986-sap-basis-mini-gpt-demo.static.hf.space (RUNNING; SM37 example → KB-13 + sources; 26 curated cards, public-safe browser mode).
- A follow-up docs commit records these publication, Release and CI details.

## 16. GGUF export for llama.cpp (clean model)

- User asked why we can have GGUF. The clean 5.34M model maps directly onto llama.cpp's `llama` architecture: RMSNorm, causal attention, SwiGLU and tied embeddings, and its adjacent-pair RoPE is exactly GGML's NORMAL RoPE for `LLM_ARCH_LLAMA` (no Q/K permutation needed, unlike HF Llama split-half checkpoints). The only model change needed was metadata/tokenizer serialization, not retraining.
- Added `scripts/export_gguf.py`: maps PyTorch tensors to `token_embd.weight`, `output_norm.weight`, `blk.{i}.{attn_norm,attn_q,attn_k,attn_v,attn_output,ffn_norm,ffn_gate,ffn_up,ffn_down}.weight`; skips `output.weight` for tied embeddings; writes `general.architecture=llama`, F16 matrices + F32 norms (`MOSTLY_F16`), and GPT-2 byte-level BPE tokenizer metadata (2,048 tokens, 1,787 merges, CONTROL specials, BOS 1 / EOS 4 / PAD 0, add_bos/add_eos false) plus an embedded Jinja chat template reproducing the exact training format and injecting the default system prompt if absent. Supports `--outtype f32` for logit checks.
- Exported `models/clean_mini/basis-mini-clean-mini-f16.gguf`: **10,763,392 bytes**, SHA-256 `990398f87d8fa4ecfc73ab8430f0f6fe4c810d7e1487ababa354388964c5c04c`; 56 tensors, 5,344,512 stored parameters. A temporary F32 export (21,445,760 bytes, SHA-256 `8c967fb2…`) was used for validation and is not committed.
- Local llama.cpp validation (official Windows CPU x64 build `b13368-7b923e60a`, downloaded to the temp folder only): both F32 and F16 GGUFs loaded and ran. On 4 prompts (SM59, SM37, STMS, SU53) token IDs matched `ByteBPETokenizer` exactly and greedy 180-token outputs matched PyTorch exactly for F32 and F16; embedded chat-template mode in `llama-cli` reproduced the SM59 greedy answer; extra non-ASCII/whitespace prompts also tokenized identically. Evidence: `reports/gguf_validation.json`.
- Added `gguf>=0.19` to `[dev]` and a `[gguf]` extra; `.gitignore` allows only `models/clean_mini/*.gguf`.
- Tests added (`tests/test_gguf.py`): committed file size/SHA-256; GGUF architecture/geometry/tokenizer/chat-template metadata; all 56 tensors match `best.pt` with no RoPE permutation (F16 matrices exact after F16 cast, F32 norms exact); re-export to a temp path is byte-identical. Total suite now **23 tests**.
- Updated `models/clean_mini/README.md`, `README.md`, `docs/{deployment,evaluation,model_card,runbook,setup}.md`, slides/deck (GGUF + llama.cpp run instructions), and added the GGUF asset to GitHub Release `v0.3.0`.
- Commits pushed to `main`:
  1. `b5a95f9` feat: add llama.cpp GGUF export and validation for clean model
  2. `664940b` docs: document GGUF/llama.cpp usage and update deck
- GitHub Actions CI run **51060671850** passed in **1m 2s** (23 tests including GGUF metadata, tensor parity with `best.pt`, and byte-identical re-export; lint + ruff).
- GitHub Release **v0.3.0** updated (https://github.com/Shally1986/sap-basis-mini-gpt/releases/tag/v0.3.0): added asset `basis-mini-clean-mini-f16.gguf` (10,763,392 bytes; Release digest `sha256:990398f8…` matches local SHA-256), notes now describe PyTorch + GGUF usage/validation. Download: https://github.com/Shally1986/sap-basis-mini-gpt/releases/download/v0.3.0/basis-mini-clean-mini-f16.gguf. A follow-up docs commit records this publication/CI note.
