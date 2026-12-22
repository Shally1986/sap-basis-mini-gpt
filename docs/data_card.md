# Data Card — SAP Basis Hugging Face dataset (local PoC slice)

## Identity

| Field | Value |
|---|---|
| Dataset | `orkungedik/SAP-basis-dataset` on Hugging Face |
| Revision used | `e296c1d8d7d92cc58403fa32ad9ebb005f7b2ee1` |
| File used | `data/train-00000-of-00001.parquet` |
| Size / hash | 4,100,941 bytes · SHA-256 `30f982a35d5016feba6cd5a070400c783ab19929d88c4e7aed0bc3dcbcf506ce` |
| Source URL | `https://huggingface.co/datasets/orkungedik/SAP-basis-dataset/resolve/main/data/train-00000-of-00001.parquet` |
| Licence tag on source | `apache-2.0` (uploader-applied; provenance of the underlying text is not independently verified) |
| Access | Public parquet downloaded locally; raw data is **not committed** to this repository |

> The repository's dataset viewer previously showed a 771-row `question`/`reasoning`/`answer` version. The current revision actually serves **3,931 rows** with two columns, `header` and `content`. This project uses the current parquet only.

## What is actually in the dataset?

A local audit found that the parquet is a **mixed collection of SAP-related documents** rather than one clean SAP Basis troubleshooting guide. It includes chunks that read like SAP HANA troubleshooting/performance material, and many chunks from other SAP guides (SAP BTP / Cloud Foundry / ABAP environment, S/4HANA security and application guides, reference tables, etc.). Section numbers restart across documents, so the same number prefix can appear in unrelated documents.

This matters for interpretation:

- The corpus is useful for a **proof of concept** ("can we build and train an LLM locally from scratch?").
- It is **not** a curated SAP Basis troubleshooting corpus and outputs often blend topics (for example, a HANA question answered with BTP cockpit steps).

### Excluded file: `trans.csv`

The repository also contains `trans.csv` (~12,500 lines). It was **deliberately never downloaded or used**. It contains:

- broad transaction-code listings unrelated to Basis troubleshooting, and
- rows with real personal contact details (names, corporate email addresses and phone numbers).

### Personal data found in the parquet

The parquet itself also contains a block of contact-list rows with real names, company email addresses and phone numbers. Our automated scan flags and drops these rows before writing any training data. Detection is regex-based and conservative: a few technical rows (for example, table ranges with phone-like formatting) are also dropped.

## Cleaning pipeline (`src/basisllm/data_prep.py`)

1. Download only the parquet shard; never `trans.csv`.
2. Drop rows with empty `header` or `content`.
3. Drop rows whose header/content match email or phone-shaped PII patterns. Matched values are never written to logs or reports.
4. Remove the duplicated leading markdown heading from `content`.
5. Drop bodies shorter than 80 characters or longer than **12,000 characters** (giant reference-table dumps that would dominate training).
6. Drop exact duplicates after whitespace/case normalisation.
7. Derive a question-style prompt from the cleaned heading using one of four templates (or keep an existing question heading).
8. Split by **section groups** — the first three numeric components of the heading (e.g. `3.1.5`) or `misc` — so related sections stay in the same split.

### Funnel

| Stage | Rows |
|---|---:|
| Source parquet | 3,931 |
| Dropped: empty | 0 |
| Dropped: shorter than 80 chars | 181 |
| Dropped: longer than 12,000 chars | 121 |
| Dropped: PII/contact rows | 108 |
| Dropped: exact duplicates | 65 |
| **Kept after cleaning** | **3,456** |

PII drops by kind (a row can match both): email 91, phone 79.

### Splits

| Split | Rows | Share | Section groups |
|---|---:|---:|---:|
| Train | 2,765 | 80.0% | 214 |
| Validation | 346 | 10.0% | 162 |
| Test | 345 | 10.0% | 161 |

Because whole section groups are held out, validation and test sections are unseen during training. They can still differ in topic mix from training (which is why test loss can be lower than validation loss).

### Text statistics after cleaning

| Metric | Value |
|---|---:|
| Total response characters | 8,371,278 |
| Mean / median response characters | 2,422 / 1,693 |
| p95 / p99 / max response characters | 7,328 / 10,374 / 11,988 |
| Mean / p95 response words | 323.6 / 920.8 |

## Tokenisation statistics

Tokenizer: byte-level BPE trained from scratch on the training split (4,000,000 characters), vocab 2,048 (5 special + 256 byte + 1,787 learned merges), 5.5 s training time.

| Split | Mean tokens per example (prompt + response) | p50 | p95 | Max | Chars / token |
|---|---:|---:|---:|---:|---:|
| Train | 754.3 | 559 | 2,008 | 4,017 | 3.165 |
| Validation | 774.3 | 588 | 1,967 | 4,383 | 3.199 |
| Test | 834.0 | 693 | 2,072 | 3,515 | 3.171 |

With the 1,024-token context, many longer sections span more than one packed block.

## Recommended use and restrictions

**This repository uses the data for:** a local, educational proof of concept; training small research models; measuring how a from-scratch pipeline behaves on a real (if messy) dataset.

**Do not:**

- redistribute the raw or cleaned dataset, `trans.csv`, or any checkpoint/archive containing it;
- present the trained model as an authoritative SAP Basis advisor;
- assume the uploader's `apache-2.0` tag settles the rights to the underlying SAP-derived text — the provenance is unclear and SAP's own documentation is copyrighted;
- use this data or the resulting weights commercially without legal review.

The code in this repository is MIT-licensed. That licence does **not** cover the third-party dataset. SAP and SAP Basis are trademarks of SAP SE; this project is not affiliated with or endorsed by SAP.

## Reproducibility

```powershell
.venv\Scripts\python.exe scripts\prepare_data.py
```

Raw data lands in gitignored `data/raw/`; processed splits land in gitignored `data/processed/`; summary statistics are committed in `reports/data_stats.json`.
