# Model Card — BasisMini (from-scratch local LLM PoC)

## Overview

BasisMini is a small decoder-only language model built **from scratch** in PyTorch primitives for a local proof of concept. It was trained on a local GPU (8 GB NVIDIA GPU) on a cleaned slice of the public Hugging Face dataset `orkungedik/SAP-basis-dataset`.

Two variants were trained and compared:

| Name | Layers | d_model | Heads | MLP hidden | Vocab | Context | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mini` | 6 | 256 | 4 | 704 | 2,048 | 1,024 | 5,344,512 (5.34M) |
| `base` | 4 | 384 | 6 | 1,024 | 2,048 | 1,024 | 7,867,776 (7.87M) |

The tokenizer, architecture, training loop and sampler are original code. PyTorch supplies tensors, autograd, `nn.Linear`/`nn.Embedding`, AdamW and `F.scaled_dot_product_attention`. No pre-trained weights, Hugging Face `transformers`, `tokenizers`, `accelerate` or external LLM APIs were used.

## Intended use

- Demonstrate an end-to-end local LLM engineering workflow: data audit and cleaning, BPE tokenizer training, Transformer implementation, GPU training, evaluation, KV-cache sampling and a local Gradio demo.
- Serve as a learning/portfolio artifact and a starting point for a better-scoped dataset and model.

## Out-of-scope use

- Production SAP Basis support, change execution, or any decision affecting a live SAP system.
- Reliable factual answers about SAP HANA, SAP Basis, SAP Notes or SAP BTP.
- Multi-turn chat, tool use, retrieval, code execution or citation verification.
- Public deployment of weights trained on this corpus without resolving data provenance and PII concerns.

## Training data

- Source: `orkungedik/SAP-basis-dataset` parquet shard (`header`/`content`), revision `e296c1d8...`.
- Cleaned local slice: 3,456 section examples — 2,765 train / 346 validation / 345 test by whole section groups.
- Raw data, `trans.csv` and checkpoints are gitignored and **not published** in the repository.
- See [`data_card.md`](data_card.md) for full details. Key caveat: the parquet is a mixed collection of SAP-related guides, not a curated SAP Basis troubleshooting corpus.

## Training procedure

| Setting | `mini` | `base` |
|---|---|---|
| Objective | Next-token cross-entropy on assistant tokens + `<|end|>` only (prompt/user/system tokens masked) | same |
| Optimiser | AdamW, betas (0.9, 0.95), eps 1e-8 | same |
| Learning rate | peak 8e-4, linear warmup 40 steps, cosine decay to 10% | peak 6e-4, same schedule |
| Weight decay | 0.1 on matrices, 0.0 on norms | same |
| Batch size | 16 blocks of 1,024 tokens | 12 blocks of 1,024 tokens |
| Precision | bf16 autocast on CUDA | same |
| Dropout | 0.1 | 0.1 |
| Gradient clipping | 1.0 | 1.0 |
| Epochs planned / completed | 10 / 10 (1,280 steps) | 10 / 7 partial (1,110 steps, early stop) |
| Best checkpoint | step 1,160 | step 1,020 |
| Seed | 1337 | 1337 |
| Hardware | 8 GB NVIDIA GPU | same |
| Training time | 156.2 s | 124.5 s |
| Throughput | 134,261 tokens/s avg | 109,531 tokens/s avg |
| Tokens seen | 20,971,520 | 13,639,680 |
| Peak allocated VRAM | 1,916.6 MB | 1,491.1 MB |

## Evaluation results

Assistant-token cross-entropy and perplexity on held-out section groups:

| Model | Val loss | Val ppl | Test loss | Test ppl | Best step |
|---|---:|---:|---:|---:|---:|
| `mini` | 3.0326 | 20.75 | 2.9215 | 18.57 | 1,160 |
| `base` | **3.0155** | **20.40** | **2.9005** | **18.18** | 1,020 |

Test perplexity is lower than validation perplexity for both models because the held-out splits differ in topic composition. Both models start at a validation loss around 7.7 (ppl > 2,100) and learn a clear next-token distribution; however, they remain small and heavily limited by corpus quality.

## Qualitative behaviour and limitations

- **What works:** the model learns the chat template, SAP-style headings/lists (`Prerequisites`, `Procedure`, `Related Information`), domain vocabulary and basic guide-like formatting. On some HANA-related prompts (for example, *"How do I handle HANA System Replication?"*) it produces a plausible procedure-shaped answer.
- **What fails:** answers frequently blend SAP HANA troubleshooting with SAP BTP/Cloud content, repeat phrases, produce malformed tables or steps, and cite wrong or non-existent SAP Notes. In the demo screenshot the model emits `"SAP Note 21592"`, which should not be trusted. Generic or unseen questions get generic or irrelevant text.
- **No factual guarantee:** this is a pure next-token model without retrieval or verification.
- **Model-selection note:** `base` has slightly better held-out perplexity; `mini` is the default in the local demo because it is smaller, faster, and produced slightly more coherent outputs on the hand-picked example prompts. Both can be selected in the app.

## Ethical, legal and privacy considerations

- The source dataset's licence metadata says Apache-2.0, but its actual text appears to include SAP-derived documentation and contact data. Provenance is unresolved; raw data and checkpoints are kept local only.
- Raw and cleaned data must never be committed. Do not publish the local checkpoints or a public demo trained on this data without legal review and a clean corpus.
- SAP and SAP Basis are trademarks of SAP SE. This project is not affiliated with or endorsed by SAP.
- Generated text can be wrong and should never be used as operational SAP advice.

## Licence

Source code and original documentation: MIT. Dataset, checkpoints and generated outputs are not covered by that licence.
