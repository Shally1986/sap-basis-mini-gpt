# Model Card — BasisMini v2 tiny LLMs (experimental panel) + retrieval helper

> **Important:** in the current combined demo, the **retrieval-grounded helper is the primary answer path**. The models described here are the from-scratch **experimental tiny-LLM panel**. Their output is explicitly marked unverified and never contributes facts to the grounded answer.

> **Two model tracks now exist:**
> 1. **v2 mini/base (not published):** trained on local HF dataset sections + synthetic Q&A; documented below; checkpoints stay local.
> 2. **Clean Mini Chat (public, published on GitHub):** a separate 5.34M model trained **only** on the MIT synthetic Q&A (all 26 cards seen; 1,792 train / 208 val stratified paraphrases); best val loss **0.7563 / ppl 2.13** at step 570, 75.4 s on an 8 GB NVIDIA GPU. Files: `models/clean_mini/{best.pt,tokenizer.json,basis-mini-clean-mini-f16.gguf,README.md}`; harness: `python -m basisllm.chat_cli` (default temperature 0.3; recommended 0.2–0.4) or llama.cpp with the F16 GGUF (embedded chat template). It is downloadable from GitHub/Release v0.3.0, contains no dataset-derived weights, and is a research chat artifact — not a reliable Basis advisor. Full card: [`models/clean_mini/README.md`](../models/clean_mini/README.md).

## Overview

BasisMini contains two decoder-only models built from scratch in PyTorch primitives and trained locally on a single 8 GB NVIDIA GPU. Both were **retrained for v2** on the full cleaned dataset (no length cap), a tokenizer trained on 100% of the training text, and 1,693 synthetic Q&A pairs derived from 22 curated cards.

| Name | Layers | d_model | Heads | MLP hidden | Vocab | Context | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mini` | 6 | 256 | 4 | 704 | 2,048 | 1,024 | 5,344,512 (5.34M) |
| `base` | 4 | 384 | 6 | 1,024 | 2,048 | 1,024 | 7,867,776 (7.87M) |

No pre-trained weights, `transformers`, `tokenizers`, `accelerate` or external LLM APIs were used in model training. (Zero-cost OpenCode Go models were used only to generate synthetic training text from the curated cards.)

## Intended use

- Demonstrate the complete local LLM engineering workflow (BPE tokenizer, Transformer, training loop, KV cache, evaluation, demo) on consumer hardware.
- Serve as a separate **experimental** panel to compare the tiny model's raw output with the cited, retrieval-grounded answer.
- Research/portfolio artifact and a base for future work (cleaner corpus, larger models, guarded LLM rephrasing).

## Out-of-scope use

- Production SAP Basis support or any decision affecting a live SAP system.
- Reliable factual SAP answers, SAP Note citations, or SAP BTP/S/4HANA guidance.
- Multi-turn chat, retrieval-grounded generation, tool use or citation verification.
- Public hosting of weights trained on the local dataset without resolving provenance/PII.

## Training data v2

- **Real dataset sections (local only):** 3,577 kept sections, no character cap, split 2,861 train / 358 val / 358 test by whole section groups. Train includes 121 sections >12k chars (max 264,923 chars).
- **Synthetic Q&A:** 1,693 train pairs derived from 22 curated cards; 1,012 procedural + 988 from zero-cost OpenCode Go models (`subq-savant-1.4-free`, `beam-contributor`, `iceman-contributor-free`).
- **LLM training file:** 4,554 examples, 3,161,616 raw tokens, 3,088 packed blocks, 2,685,298 scored assistant tokens (84.9%).
- **Synthetic holdout:** 307 pairs from 4 unseen cards (`spool-printing-failure`, `transport-import-failure`, `hana-system-replication`, `authorization-failures`) — excluded from synthetic training and used only for an unseen-card LLM evaluation.
- See `docs/data_card.md` for full details and validation rules.

## Training procedure (v2)

| Setting | `mini` | `base` |
|---|---|---|
| Objective | Next-token cross-entropy on assistant tokens + `<|end|>` only | same |
| Optimiser | AdamW, betas (0.9, 0.95), eps 1e-8 | same |
| Weight decay | 0.1 matrices / 0.0 norms | same |
| LR schedule | peak 8e-4, 40 warmup steps, cosine to 10% | peak 6e-4, same |
| Batch size | 16 × 1,024-token blocks | 12 × 1,024-token blocks |
| Dropout | 0.1 | 0.1 |
| Grad clip | 1.0 | 1.0 |
| Precision | bf16 autocast (CUDA) | same |
| Evaluation interval / patience | every 60 steps / 4 evals | every 50 steps / 4 evals |
| Planned / completed steps | 1,930 / 1,620 (early stop) | 2,580 / 1,500 (early stop) |
| Best step / epoch | 1,380 / 8 | 1,300 / 6 |
| Wall time | 192.5 s | 157.0 s |
| Avg throughput | 137,858 tokens/s | 117,374 tokens/s |
| Tokens seen | 26.54M | 18.43M |
| Peak allocated VRAM | 1,919.6 MB | 1,494.2 MB |
| Seed | 1337 | 1337 |
| Hardware | Single 8 GB NVIDIA GPU | same |

## Evaluation (v2)

Assistant-token loss/perplexity on **real held-out sections** (val/test now include large reference-table sections; not directly comparable to v1):

| Model | Best step | Val loss | Val ppl | Test loss | Test ppl | v1 test ppl (reference) |
|---|---:|---:|---:|---:|---:|---:|
| `mini` | 1,380 | **3.1096** | **22.41** | **3.0047** | **20.18** | 18.57 (smaller capped split) |
| `base` | 1,300 | 3.1243 | 22.74 | 3.0211 | 20.51 | 18.18 (smaller capped split) |

**Synthetic Q&A from 4 unseen cards** (307 pairs, 95,071 scored tokens; these cards were never in synthetic training):

| Model | Loss | Perplexity |
|---|---:|---:|
| `mini` | 3.7842 | 44.00 |
| `base` | 3.7066 | 40.72 |

v1 metrics are preserved in `reports/v1/`.

## Qualitative behaviour and limitations

- **What improved:** v2 `mini` is slightly better than `base` on the real held-out sections; both saw more real text (all kept rows), a tokenizer fitted on the full training text, and 1,693 Q&A examples; the separate synthetic holdout confirms the models learn Q&A-style outputs for cards seen in synthetic training.
- **What still fails:** on the 4 unseen cards, synthetic Q&A perplexity is ~41–44 and sample generations pick the wrong card topic. Real-section samples on mixed BTP/S/4 content remain incoherent. The tiny LLM is **not** a knowledge source.
- **Demo role:** the experimental panel shows what the from-scratch model produces for the same question; it is clearly marked unverified and visually separated from the grounded answer.
- **Why not use it as primary:** retrieval evaluation reaches 52/52 grounded answers with citations, whereas the tiny LLM cannot reliably answer arbitrary Basis questions.

## Ethical, legal and privacy considerations

- The Hugging Face dataset has unresolved provenance (tagged Apache-2.0, appears to contain SAP-derived text and contact data); raw data and dataset-derived checkpoints stay local only.
- Curated cards and synthetic Q&A are original/MIT and public-safe; synthetic generation used zero-cost OpenCode Go models (no payments).
- Generated text can be wrong; never use it as operational SAP advice.
- SAP and SAP Basis are trademarks of SAP SE; not affiliated or endorsed.

## Licence

Code, curated cards and synthetic Q&A: MIT. Third-party dataset, local checkpoints and dataset-derived outputs: not covered by MIT and not redistributed.
