# Data Card — SAP Basis Hugging Face dataset (v2, all kept rows) + curated KB & synthetic Q&A

This project uses three data layers. Only the curated cards and the synthetic Q&A derived from them are
committed; the third-party Hugging Face dataset stays local.

| Layer | Committed? | Used for | Licence / provenance |
|---|---|---|---|
| **A. Curated Basis KB** — `knowledge/basis_kb.yaml` | Yes | Grounded answers (retrieval), synthetic data seed | Original, written for this PoC, MIT |
| **B. Synthetic Q&A** — `knowledge/synthetic/` | Yes | Tiny-LLM training + unseen-card LLM eval | Generated only from Layer A cards, MIT |
| **C. Hugging Face dataset** — `orkungedik/SAP-basis-dataset` | **No** (local only) | Tiny-LLM training + supplementary retrieval excerpts | Uploader tagged Apache-2.0; underlying text provenance unresolved |

---

## Layer C — Hugging Face dataset (local only)

### Identity

| Field | Value |
|---|---|
| Dataset | `orkungedik/SAP-basis-dataset` |
| Revision used | `e296c1d8d7d92cc58403fa32ad9ebb005f7b2ee1` |
| File used | `data/train-00000-of-00001.parquet` |
| Size / hash | 4,100,941 bytes · SHA-256 `30f982a35d5016feba6cd5a070400c783ab19929d88c4e7aed0bc3dcbcf506ce` |
| Source URL | `https://huggingface.co/datasets/orkungedik/SAP-basis-dataset/resolve/main/data/train-00000-of-00001.parquet` |
| Access | Public parquet downloaded to gitignored `data/raw/`; **never committed** |

The repository's dataset viewer previously showed a 771-row `question`/`reasoning`/`answer` version. The current revision actually serves **3,931 rows** with two columns, `header` and `content`.

### What is actually in the parquet?

The parquet is a **mixed collection of SAP-related documents**, not one clean SAP Basis troubleshooting guide. It includes HANA troubleshooting/performance material alongside chunks from SAP BTP/Cloud, S/4HANA security and application guides, and very large reference tables. Section numbers restart across documents.

### Excluded file: `trans.csv`

`trans.csv` (~12,500 lines) was **deliberately never downloaded or used**: it contains unrelated transaction-code listings plus real names, corporate email addresses and phone numbers. The parquet itself also contains contact-list rows; those are dropped by the PII scan below.

### Cleaning pipeline v2 (`src/basisllm/data_prep.py`)

1. Download only the parquet shard; never `trans.csv`.
2. Drop rows with empty `header` or `content`.
3. Drop rows whose header/content match email or phone-shaped PII patterns (matched values are never written to logs or reports).
4. Remove the duplicated leading markdown heading from `content`.
5. Drop bodies shorter than 80 characters.
6. **Keep all body lengths** — no maximum character cap (v1 dropped rows >12,000 chars; v2 includes them).
7. Drop exact duplicates after whitespace/case normalisation.
8. Derive a question-style prompt from the cleaned heading (or keep an existing question heading).
9. Split by **section groups** — the first three numeric components of the heading (e.g. `3.1.5`) or `misc`.

### Cleaning funnel (v2)

| Stage | Rows |
|---|---:|
| Source parquet | 3,931 |
| Dropped: empty | 0 |
| Dropped: shorter than 80 chars | 181 |
| Dropped: PII/contact rows | 108 |
| Dropped: exact duplicates | 65 |
| **Kept after cleaning (no length cap)** | **3,577** |

PII drops by kind (a row can match both): email 91, phone 79. The phone heuristic is conservative and also drops a small number of technical rows with phone-shaped strings; that trade-off is intentional.

### Long sections now included

| Metric | Value |
|---|---:|
| Rows > 12,000 characters | 121 |
| Rows > 24,000 characters | 32 |
| Maximum response characters | 264,923 |

### Splits (v2, 80/10/10 by whole section groups)

| Split | Rows | Share |
|---|---:|---:|
| Train | 2,861 | 79.98% |
| Validation | 358 | 10.01% |
| Test | 358 | 10.01% |

Whole section groups are held out, so validation/test groups are unseen during training. They differ in topic/length mix (test includes very large reference sections), which is why v2 perplexities are not comparable to v1.

### Text statistics after cleaning (v2)

| Metric | Value |
|---|---:|
| Total response characters | 11,620,778 |
| Mean / median response characters | 3,248.7 / 1,760 |
| p90 / p95 / p99 / max characters | 6,560 / 9,769.8 / 23,558.8 / 264,923 |
| Mean / p95 response words | 387.9 / 1,152.2 |

### Tokenizer statistics v2

Tokenizer: byte-level BPE trained from scratch on **100% of the 10,601,005 characters** of v2 training text (real train sections + synthetic train Q&A; no cap), vocab 2,048 = 5 special + 256 byte + 1,787 learned merges. Training time **10.0 s**.

| Split | Mean tokens/example (prompt+response) | p50 | p95 | Max | Chars/token |
|---|---:|---:|---:|---:|---:|
| Train v2 (4,554 examples) | 694.3 | 468 | 1,999 | 12,842 | 3.244 |
| Validation v2 (358 real sections) | 1,070.8 | 702 | 2,847 | 29,977 | 3.978 |
| Test v2 (358 real sections) | 1,164.5 | 667 | 2,697 | 42,483 | 3.836 |
| Synthetic unseen-card test (307 pairs) | 418.4 | 420 | 647 | 660 | 2.610 |

The 264k-character reference rows span many 1,024-token blocks; packing handles them, but they also make validation/test loss harder and more table-like.

---

## Layer A — Curated Basis knowledge base (committed, MIT)

`knowledge/basis_kb.yaml` contains **26 original troubleshooting cards** written for this PoC. Each card contains: id, title, category, summary, question examples, keywords, tcodes, likely causes, checks, next steps, cautions, escalation criteria.

Coverage: system availability/startup, database connectivity, performance/workload, diagnostics/logs, background jobs, output/spool, transports, interfaces/RFC, users/security, SAP HANA, support evidence.

Guardrails (enforced by tests):

- No copied SAP documentation text and **no SAP Note numbers** (`SAP Note <number>` is rejected by test).
- Generic, vendor-neutral checks; no invented OS commands or parameter thresholds.
- Retrieval evaluation set in `knowledge/retrieval_eval.yaml`: 52 curated questions (two per card) + 6 out-of-scope questions.

Retrieval results: top-1 100%, top-3 100%, MRR 1.000, grounded-answer accuracy 100%, out-of-scope rejection 100% (58 cases; in-house regression suite). See `reports/retrieval_eval.json`.

---

## Layer B — Synthetic Q&A (committed, MIT)

Generated by `scripts/generate_synthetic.py` **only from Layer A cards**. No SAP documentation, no Hugging Face dataset rows and no customer data were used to generate these pairs.

### Volume and generators

| Metric | Value |
|---|---:|
| Total pairs | **2,000** |
| Training pairs (22 cards) | 1,693 |
| Unseen-card test pairs (4 held-out cards) | 307 |
| Procedural (templates + deterministic renderings) | 1,012 |
| External via zero-cost OpenCode Go models | 988 |
| — `opencode-go/subq-savant-1.4-free` | 336 |
| — `opencode-go/beam-contributor` | 329 |
| — `opencode-go/iceman-contributor-free` | 323 |
| Unique normalized questions | 2,000 / 2,000 |
| External validation rejections | 15 (10 off-topic questions, 2 meta/refusal text, 3 duplicate questions) |

**Holdout cards (excluded from synthetic training, used only for unseen-card LLM evaluation):** `spool-printing-failure`, `transport-import-failure`, `hana-system-replication`, `authorization-failures`. All remaining 22 cards appear in training only.

### External generation and validation

- Prompt: full card fields + strict instructions: only facts from the card, only allowed tcodes, no SAP Note numbers/OS commands/thresholds, concise answers, valid JSON `{"pairs": [...]}`.
- Free-tier note: initial calls to `opencode/*-free` models hit the workspace free-usage limit (HTTP 429, ~70 min reset). Final generation used the zero-cost OpenCode Go models above via local `opencode-cli.exe`; `beam-contributor` was independently confirmed at $0 input/output cache pricing.
- Validation per external pair: non-empty and length bounds; no meta/refusal phrases; no SAP Note numbers; every recognised tcode must appear in the source card; question shares at least one content token with the card; answer shares at least 22% of tokens with card vocabulary and has at least 25 content tokens.
- 15 candidates rejected; all shorts were topped up procedurally so each card has exactly its quota (77 pairs for 24 cards, 76 for the last 2 cards in KB order).
- External cache/raw responses are local and gitignored; final selected pairs and `manifest.json` are committed.

### Synthetic data files

- `knowledge/synthetic/train.jsonl` — 1,693 pairs (22 cards)
- `knowledge/synthetic/test_unseen_cards.jsonl` — 307 pairs (4 cards)
- `knowledge/synthetic/manifest.json` — generators, models, per-card quotas, validation rejections, holdout list

---

## Recommended use and restrictions

**This project uses the data for:** a local educational/engineering proof of concept; citation-grounded retrieval answers; training tiny research models; documenting honest limitations.

**Do not:**

- redistribute the raw or cleaned Hugging Face dataset, `trans.csv`, or any dataset-derived checkpoint/archive;
- present the tiny LLM or the generic curated cards as an authoritative SAP Basis advisor;
- assume the uploader's `apache-2.0` tag settles the rights to the underlying SAP-derived text;
- use dataset-derived material commercially without legal review.

Code, curated cards and synthetic Q&A are MIT-licensed. The third-party dataset is not covered by that licence. SAP and SAP Basis are trademarks of SAP SE; this project is not affiliated with or endorsed by SAP.
