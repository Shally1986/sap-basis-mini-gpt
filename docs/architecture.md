# Architecture

BasisMini v2 combines two complementary tracks:

1. **Retrieval-grounded helper (primary, trustworthy path):** deterministic, cited answers composed from curated Basis cards + local dataset excerpts; no LLM-generated facts.
2. **From-scratch tiny LLM (experimental):** decoder-only GPT written in PyTorch primitives, retrained on all kept dataset rows (no length cap), 100% tokenizer training text, and 2,000 synthetic Q&A pairs derived from the curated cards.

```mermaid
flowchart TB
    subgraph Sources
        KB[Curated Basis KB<br/>26 cards · MIT]
        DS[HF dataset parquet<br/>3,931 rows → 3,577 kept · local only]
        SYN[Synthetic Q&A<br/>2,000 pairs · generated from KB only]
    end

    KB --> IDX1[BM25 curated index]
    DS --> IDX2[BM25 local-dataset index]
    IDX1 --> RET[Retriever + confidence rules]
    IDX2 --> RET
    RET --> ANS[Deterministic grounded answer<br/>cards / extractive excerpts + citations]
    RET --> SRC[Retrieved sources panel]
    RET --> FALLBACK[No reliable match<br/>no guessing]

    KB --> GEN[Procedural + OpenCode Go zero-cost models<br/>validation: tcodes, no notes, overlap]
    GEN --> SYN
    DS --> PIPE[prepare_training_v2<br/>real train + synthetic train]
    SYN --> PIPE
    PIPE --> TOK[BPE tokenizer from scratch<br/>100% of 10.6M chars]
    PIPE --> LLM[GPT mini/base<br/>RoPE · RMSNorm · SwiGLU · SDPA]
    TOK --> LLM
    LLM --> NOTE[Experimental tiny-LLM panel<br/>unverified, never in grounded answer]
```

## 1. Curated Basis knowledge base

`knowledge/basis_kb.yaml` — 26 original cards across availability/startup, database connectivity, performance, diagnostics/logs, background jobs, spool, transports, RFC/IDoc, users/security, HANA and support evidence. Each card carries structured fields (summary, likely causes, checks, next steps, cautions, escalation criteria, tcodes, keywords, question examples).

- No SAP documentation text is copied; no SAP Note numbers are allowed (enforced by tests).
- `knowledge/retrieval_eval.yaml` holds 52 curated-card evaluation questions (two per card) plus 6 out-of-scope questions.

## 2. Retrieval-grounded helper (`src/basisllm/retrieval.py`)

- **Tokenisation for retrieval:** lowercase alphanumeric tokens with question stopwords removed; tcodes (e.g. `SM37`, `STMS`) remain distinct tokens.
- **Two BM25 indexes** (k1=1.5, b=0.75), built separately so confidence thresholds are calibrated per source:
  - curated cards: weighted fields — title ×3, keywords ×3, tcodes ×3, question examples ×2, body ×1;
  - local dataset sections: title ×3 + body; loaded from gitignored `data/processed` if present.
- **Confidence:**
  - curated card: High if score ≥ 10 and query coverage ≥ 0.34; Medium if score ≥ 4 and coverage ≥ 0.2;
  - dataset section: Medium only if score ≥ 7, coverage ≥ 0.67 and ≥ 2 matched query terms; otherwise not used.
- **Answer composition (deterministic, no model):**
  1. If a curated card is valid, render its structured fields and citation `[KB-xx]`. Close related cards and strongly matching dataset excerpts may be appended.
  2. Supplementary dataset excerpts must be clearly on-topic: coverage ≥ 0.75, or coverage ≥ 0.6 with ≥ 2 query terms in the section title.
  3. If no curated card is valid but a dataset section passes the stricter threshold, return a labelled **extractive excerpt** (`[DS:row_xxxxx]`) with no added steps and a partial-coverage warning.
  4. Otherwise return **“No reliable match in the local knowledge base”**, with closest low-confidence topics listed but not used as an answer.
- **Sources panel:** each hit shows citation, source type, title, category, BM25 score, query coverage and top checks/extracted snippet.
- **CLI:** `python -m basisllm.retrieval "question" [--json] [--no-dataset]`.

## 3. Synthetic Q&A generation (`scripts/generate_synthetic.py`)

Two generators are combined, both sourced only from curated cards:

1. **Procedural (1,012 pairs):** question templates from card title/examples/causes/tcodes/category with context prefixes; four deterministic answer styles using only card fields.
2. **External zero-cost OpenCode Go models (988 pairs):** local `opencode-cli.exe run --model ... --format json` calls using `opencode-go/subq-savant-1.4-free`, `opencode-go/iceman-contributor-free`, `opencode-go/beam-contributor`. Each call asks for 12 strict JSON Q&A pairs from one card. 4–5 calls per card were run with 6 workers (~19 min); raw responses are cached locally under `data/synthetic_cache_go/` (gitignored).

**Validation** (external pairs): JSON parsing; length limits; no meta/refusal phrases; no SAP Note references; all recognised tcodes must occur in the source card; question must share a content token with the card; answer must share ≥ 22% of its content tokens with the card and have ≥ 25 content tokens. 15 external candidates were rejected; all cards still met quotas.

**Splits:** 4 holdout cards (`spool-printing-failure`, `transport-import-failure`, `hana-system-replication`, `authorization-failures`) contribute **only** to `test_unseen_cards.jsonl` (307 pairs). The other 22 cards contribute 1,693 training pairs. 2,000 total, all questions unique.

## 4. Full-data v2 preparation

- **Real dataset:** `data_prep.py` removes the 12k cap: 3,931 → 3,577 kept rows (drops 181 short, 108 PII, 65 duplicates); splits 2,861/358/358 by whole section groups; 121 rows >12k chars, 32 >24k, max 264,923 chars.
- **`prepare_training_v2.py`** writes local `data/training/`:
  - `train.jsonl` = 2,861 real train + 1,693 synthetic train = 4,554 examples (shuffled, seed 1337), tagged `source`;
  - `val.jsonl` / `test.jsonl` = real validation/test sections (358 each) for early stopping and real-section metrics;
  - `data/training_synth_eval/test.jsonl` = 307 synthetic unseen-card pairs for LLM evaluation only.
- **Tokenizer (`build_tokenizer.py`):** byte-level BPE trained on **100% of the 10,601,005 training characters** (no cap), 10.0 s, vocab 2,048 = 5 special + 256 byte + 1,787 merges. Merges learned from all train responses + prompts; saved with every checkpoint.

## 5. Tiny LLM (`model.py`, `train.py`, `generate.py`)

- **Architecture:** token embeddings, pre-norm RMSNorm, RoPE, causal multi-head self-attention via `F.scaled_dot_product_attention`, SwiGLU, tied LM head, optional KV cache.
- **Configs:** `mini` 6 layers / d=256 / 4 heads / MLP 704 → 5.34M; `base` 4 layers / d=384 / 6 heads / MLP 1,024 → 7.87M; context 1,024; vocab 2,048; dropout 0.1.
- **Objective:** packed 1,024-token blocks; cross-entropy on assistant answer tokens + `<|end|>` only (system/user tokens masked). v2 train: 4,554 examples, 3,161,616 raw tokens, 3,088 blocks, 2,685,298 scored assistant tokens.
- **Training v2:** AdamW (β 0.9/0.95, weight decay 0.1 on matrices), warmup 40 + cosine decay, grad clip 1.0, bf16 autocast, batch 16 (`mini`) / 12 (`base`), early stopping patience 4, eval every 60/50 steps.
- **Sampling:** temperature, top-k, top-p, repetition penalty, seeded generator, KV cache, suppression of non-end special tokens, stop at `<|end|>`.
- **Checkpoints:** self-contained `checkpoints/<name>/{best,latest}.pt` + `tokenizer.json` (local only). v1 checkpoints preserved under `checkpoints/v1/`.

## 6. Combined demo (`app.py`, Layout A)

- **Top / primary:** question box + example dropdown → grounded lookup → cited answer card + confidence/status line + retrieved sources panel.
- **Bottom / separate accordion:** from-scratch tiny-LLM note (`mini v2` / `base v2`, sampling controls). Output is prefixed “Experimental tiny-LLM note” / “Unverified model output” and is never used by the grounded composer.
- **Escape guard:** tag-like `<` is escaped in rendered markdown; blockquotes and lists are preserved.

## 7. Evaluation

- `scripts/evaluate_retrieval.py` → `reports/retrieval_eval.json` (top-1/top-3/MRR, grounded-answer accuracy, out-of-scope no-match).
- `basisllm.evaluate` → real val/test metrics + samples; synthetic unseen-card eval via `--data-dir data/training_synth_eval`.
- `scripts/make_report.py` → `reports/summary.json` and figures (`training_curves.png`, `model_comparison.png`, `data_overview.png`, `results_overview.png`).

## What is genuinely from scratch?

- **From scratch:** data cleaning, prompt construction, BPE tokenizer, Transformer architecture, training loop, KV-cache sampler, BM25 retriever, grounded composer, synthetic generator and demo.
- **Standard building blocks:** PyTorch tensors/autograd/layers/SDPA/AdamW, Python stdlib, Gradio UI, matplotlib/pptx for reports.
- **Not used:** Hugging Face `transformers`/`tokenizers`/`accelerate`/`peft`, pre-trained LLM weights, paid APIs. External synthetic paraphrases used zero-cost OpenCode Go models only (no monetary cost; verified $0/1M for all three).
