# Evaluation

Two evaluation tracks are reported: **(A) retrieval-grounded helper** (primary answer path) and **(B) from-scratch tiny LLM v2** (experimental panel). v1 LLM results are preserved in `reports/v1/`.

---

## A. Retrieval-grounded helper

### Setup

- **Test set:** `knowledge/retrieval_eval.yaml` — **58 cases**:
  - 52 curated-card cases: two independently phrased Basis questions per card (26 cards);
  - 6 out-of-scope questions (cake recipe, football, poem, capital of France, joke, sourdough) that must receive no grounded answer.
- **Index:** 26 curated cards + 3,577 cleaned local dataset sections (dataset enabled, matching the demo). Build time **2.30 s**; mean answer time **14.6 ms**.
- **Thresholds:** curated min score 4.0, high score 10.0 (coverage gates 0.2/0.34); dataset min score 7.0, coverage ≥ 0.67, ≥ 2 matched terms.
- **Frozen evaluation:** we added realistic phrasing examples for 5 initially failing/ambiguous cases and removed two generic filler-word classes; the suite is an in-house regression test, not an external benchmark.

### Results (`reports/retrieval_eval.json`)

| Metric | Result |
|---|---:|
| Curated Top-1 accuracy | **100%** (52/52) |
| Curated Top-3 accuracy | **100%** (52/52) |
| Curated MRR | **1.000** |
| Grounded answer accuracy (primary citation = expected card) | **100%** (52/52) |
| Out-of-scope no-match rate | **100%** (6/6) |
| Index build / mean answer time | 2.30 s / 14.56 ms |

### Behaviour details

- 52/52 curated questions produced a grounded answer with the expected primary card citation `[KB-xx]`.
- Out-of-scope questions returned **“No reliable match”** with no sources above threshold.
- Supporting dataset excerpts are included only when strongly on-topic (coverage ≥ 0.75, or coverage ≥ 0.6 with ≥ 2 query terms in the title). For example:
  - HANA high-CPU question → `[KB-06] High CPU usage` + dataset excerpts `[DS:row_00047] Analysis of CPU Related Issues`, `[DS:row_00046] Indicators of CPU Related Issues`.
  - SM37-cancelled question → `[KB-13]` with no dataset excerpt (Cloud Foundry “background job” rows correctly excluded by the relevance rule).
- A query with no curated card match but strong dataset overlap (e.g. Fiori launchpad) returns a clearly labelled **extractive excerpt** with partial-coverage warning; no steps are generated.
- Limitations: KB covers 26 topics with generic original guidance; questions outside those topics will often get “No reliable match” or a partial dataset excerpt. The 100% score reflects an in-house suite built alongside the cards.

![Combined results](figures/results_overview.png)

---

## B. From-scratch tiny LLM v2 (experimental)

### Setup

- **Training data:** 4,554 examples (2,861 real train sections with no length cap + 1,693 synthetic Q&A from 22 cards); 3,161,616 raw tokens; 3,088 blocks.
- **Validation/test (real):** 358 sections each (346,571 / 380,152 scored assistant tokens); each section group held out whole.
- **Synthetic unseen-card eval:** 307 Q&A pairs from 4 cards excluded from synthetic training (`data/training_synth_eval/test.jsonl`).
- **Checkpoints:** best validation-loss checkpoint (`checkpoints/mini/best.pt`, `checkpoints/base/best.pt`).

### Real held-out sections (v2) and v1 reference

| Model | Best step | Val loss | Val ppl | Test loss | Test ppl | Train time | Tokens seen | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mini` v2 | 1,380 | **3.1096** | **22.41** | **3.0047** | **20.18** | 192.5 s | 26.54M | 1,919.6 MB |
| `base` v2 | 1,300 | 3.1243 | 22.74 | 3.0211 | 20.51 | 157.0 s | 18.43M | 1,494.2 MB |
| `mini` v1 (reference) | 1,160 | 3.0326 | 20.75 | 2.9215 | 18.57 | 156.2 s | 20.97M | 1,916.6 MB |
| `base` v1 (reference) | 1,020 | 3.0155 | 20.40 | 2.9005 | 18.18 | 124.5 s | 13.64M | 1,491.1 MB |

**Not directly comparable:** v1 excluded 121 rows >12k chars and used 3,456 kept rows (splits 2,765/346/345). v2 includes all 3,577 kept rows (splits 2,861/358/358) plus synthetic Q&A in training; v2 validation/test contain much longer reference-table sections. Higher v2 perplexity on real sections is expected.

### Synthetic unseen-card Q&A evaluation (v2 only)

| Model | Loss | Perplexity | Scored tokens |
|---|---:|---:|---:|
| `mini` v2 | 3.7842 | 44.00 | 95,071 |
| `base` v2 | 3.7066 | 40.72 | 95,071 |

Samples (temperature 0.7, top-k 40, top-p 0.9, max 160 tokens) for two unseen-card questions:

| Prompt | `mini` v2 sample | `base` v2 sample |
|---|---|---|
| *What is the right troubleshooting approach for output request not printing or spool errors?* | *“### Collecting evidence for Application server cannot connect to the database …”* | *“### Many requests waiting or no free dialog work processes …”* |
| *Please list the main checks for authorization failures in SU53 or STAUTHTRACE in priority order.* | *“### SU01D: check for dispatcher, wait time, wait time …”* | *“### RFC connection fails in SM59 …”* |

The models produce Q&A-shaped/structured text but pick the **wrong card topic** on unseen cards. They do not generalise facts beyond the cards seen during synthetic training. This is the core reason the tiny LLM remains a separate experimental panel and retrieval grounding provides the real answers.

### Real-section samples (v2)

Fixed test-split prompts (e.g. *Explain Build/Assemble in an SAP Basis troubleshooting context.*) still produce mixed, sometimes incoherent SAP BTP/ABAP text. See `reports/eval_mini.json`, `reports/eval_base.json`.

### Findings

1. **Retrieval is the reliable path:** 52/52 curated answers and 6/6 correct refusals on the in-house suite.
2. **Full-data v2 training runs cleanly:** all lengths handled by packing; both models trained in 2.5–3.2 minutes; peak VRAM under 2 GB.
3. **Synthetic Q&A helps format, not unseen knowledge:** seen-card Q&A supervision teaches structure; unseen-card synthetic Q&A remains ~41–44 ppl with frequent wrong-topic generation.
4. **Mini leads on real sections, base leads on synthetic Q&A:** `mini` v2 is best on real val/test; `base` v2 is slightly better on unseen-card synthetic Q&A.
5. **Data quality remains the limiting factor**, not GPU compute.

---

## C. Public-safe outputs

### Static Hugging Face Space (curated cards only)

- Browser JS retrieval uses only the 26 curated cards (`spaces/hf_space/`), no dataset excerpts, no model weights.
- Node parity test: **52/52 curated top-1 + 6/6 out-of-scope refusals**; KB SHA-256 must match `knowledge/basis_kb.yaml`; no `.pt/.parquet/.bin/.jsonl/.py` or data dirs in the Space folder.
- Live: https://huggingface.co/spaces/shally1986/sap-basis-mini-gpt-demo (static Space; Gradio Spaces require PRO).

### Clean Mini Chat (public downloadable model, synthetic-only)

- Training: 2,000 MIT synthetic Q&A from all 26 cards; stratified split 1,792 train / 208 val; fresh BPE tokenizer on 2,033,852 clean chars; 5.34M params; 6 layers × 256; context 1,024.
- Best checkpoint: step 570, val loss **0.7563**, val ppl **2.13** (in-distribution held-out paraphrases of the same 26 cards — not unseen-card generalisation); 75.4 s, peak VRAM 975.9 MB.
- Qualitative: at temperature 0.0–0.4 the SM37-cancelled prompt returns the correct cancellation checks; at 0.6 it can drift to the neighbouring "job stays scheduled" card. Harness defaults to **temperature 0.3**; SM59 question returned a coherent RFC checklist.
- This model is public-safe because no HF dataset text or v2 weights were used. It is for harness testing/experimentation, not trustworthy advice.
- Files: `models/clean_mini/best.pt` (SHA-256 `cec71ebb…`), `tokenizer.json`, `basis-mini-clean-mini-f16.gguf` (SHA-256 `990398f8…`), `README.md`; reports `reports/training_clean_mini.json`, `eval_clean_mini.json`, `clean_model_data.json`, `gguf_validation.json`.
- GGUF export parity (llama.cpp build `b13368`, CPU x64): both F32 and F16 exports loaded and ran; token IDs matched `ByteBPETokenizer` exactly on 4 prompts (SM59, SM37, STMS, SU53); greedy 180-token outputs matched PyTorch exactly on all 4 prompts for both F32 and F16; embedded chat template verified in `llama-cli` on SM59. Details: `reports/gguf_validation.json`; exporter: `scripts/export_gguf.py`.

---

## Reproduce

```powershell
# Retrieval
.venv\Scripts\python.exe scripts\evaluate_retrieval.py

# Tiny LLM v2 (real sections + synthetic unseen-card holdout)
.venv\Scripts\python.exe -m basisllm.evaluate --checkpoint checkpoints\mini\best.pt --data-dir data\training --samples 2
.venv\Scripts\python.exe -m basisllm.evaluate --checkpoint checkpoints\base\best.pt --data-dir data\training --samples 2
.venv\Scripts\python.exe -m basisllm.evaluate --checkpoint checkpoints\mini\best.pt --data-dir data\training_synth_eval --splits test --samples 2 --out reports\eval_synth_mini.json
.venv\Scripts\python.exe -m basisllm.evaluate --checkpoint checkpoints\base\best.pt --data-dir data\training_synth_eval --splits test --samples 2 --out reports\eval_synth_base.json

# Charts + summary
.venv\Scripts\python.exe scripts\make_report.py

# Clean public chat model + harness
.venv\Scripts\python.exe scripts\train_clean_chat.py
.venv\Scripts\python.exe -m basisllm.evaluate --checkpoint models\clean_mini\best.pt --data-dir data\clean_chat --splits val --samples 3 --max-new-tokens 220 --out reports\eval_clean_mini.json
.venv\Scripts\python.exe -m basisllm.chat_cli

# GGUF export + metadata/tensor-parity/reproducibility checks
.venv\Scripts\python.exe scripts\export_gguf.py
.venv\Scripts\python.exe -m pytest -q tests\test_gguf.py
```
