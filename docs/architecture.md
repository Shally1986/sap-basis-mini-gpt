# Architecture

BasisMini is a small decoder-only language model built entirely from scratch for this proof of concept. There are no pre-trained weights and no dependency on Hugging Face `transformers`: PyTorch supplies only tensors, autograd, optimizers and the scaled dot-product attention kernel.

```mermaid
flowchart LR
    A[SAP Basis HF parquet<br/>header + content] --> B[Audit & clean<br/>PII filter · dedupe · chapter split]
    B --> C[Prompt/response JSONL<br/>train · val · test]
    C --> D[Byte-level BPE<br/>2,048 tokens, from scratch]
    C --> E[Prompt builder<br/>system + user + assistant template]
    D --> F[Packed causal blocks<br/>1,024-token windows + loss mask]
    E --> F
    F --> G[GPT<br/>RMSNorm · RoPE · SwiGLU · SDPA]
    G --> H[Checkpoints<br/>best.pt · tokenizer.json]
    H --> I[Evaluation<br/>held-out perplexity + samples]
    H --> J[Local Gradio demo]
    H --> K[Documentation + PPT]
```

## 1. Data pipeline

- **Source:** the public Hugging Face dataset `orkungedik/SAP-basis-dataset`. Only `data/train-00000-of-00001.parquet` is downloaded (3,931 rows, columns `header` and `content`).
- **Excluded:** `trans.csv` from the same repository is never downloaded. It contains unrelated transaction-code listings and personal contact information.
- **Cleaning (`basisllm/data_prep.py`):**
  - drop empty rows and rows containing email or phone-shaped PII candidates;
  - remove the leading markdown heading that repeats the row header;
  - drop bodies under 80 characters and exact duplicates;
  - derive a short title and a topic-style question from each header;
  - split by **whole top-level chapter** so related chunks never leak across train / validation / test.
- **Outputs:** gitignored `data/processed/{train,val,test}.jsonl` with fields `id`, `group`, `title`, `prompt` and `response`, plus `reports/data_stats.json`.

## 2. Byte-level BPE tokenizer (from scratch)

`basisllm/tokenizer.py` implements both BPE training and encoding/decoding:

1. Text is pre-tokenised with a GPT-2-style regular expression.
2. Each pre-token is converted to UTF-8 bytes and mapped to printable Unicode characters, so any byte sequence can be represented losslessly.
3. Starting from the 256 byte tokens, the most frequent adjacent pair is merged repeatedly until the target vocabulary size is reached. Pair counts and an inverted index make training practical in pure Python.
4. Five special tokens are reserved first: `<|pad|>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|end|>`.
5. Encoding applies learned merges in rank order inside each pre-token; decoding reverses the byte mapping. Round-trip and special-token behaviour are covered by pytest.

The tokenizer vocabulary and merges are saved as JSON next to each checkpoint (`tokenizer.json`).

## 3. Chat template and training objective

Every example is formatted with one canonical template (`basisllm/prompts.py`):

```text
<|system|>SYSTEM_PROMPT<|end|><|user|>QUESTION<|end|><|assistant|>ANSWER<|end|>
```

For training, examples are concatenated and cut into overlapping-by-one windows of `block_size + 1` tokens. Each window produces `(x, y, mask)`:

- `x` = tokens `[0 .. block_size-1]`
- `y` = tokens `[1 .. block_size]` (next-token targets)
- `mask` = 1 only where the target is an assistant answer token or `<|end|>`

The loss is cross-entropy on masked target positions only, so the model spends its capacity learning to produce answers rather than memorising questions.

## 4. Model

`basisllm/model.py` implements:

| Component | Implementation |
|---|---|
| Embeddings | Learned token embeddings, tied with the output projection |
| Normalisation | Pre-norm RMSNorm |
| Positions | Rotary position embeddings (RoPE) applied to queries and keys |
| Attention | Causal multi-head self-attention via `F.scaled_dot_product_attention`, with an optional KV cache for generation |
| Feed-forward | SwiGLU: `down(silu(gate(x)) * up(x))` |
| Output | Linear head projecting to vocabulary logits |

Configurations are YAML-driven in `configs/`:

| Config | Layers | d_model | Heads | MLP hidden | Context | Approx. params |
|---|---:|---:|---:|---:|---:|---:|
| `mini` | 6 | 256 | 4 | 704 | 1,024 | ~5.3M |
| `base` | 4 | 384 | 6 | 1,024 | 1,024 | ~7.9M |

## 5. Training loop

`basisllm/train.py`:

- AdamW with separate weight-decay groups (decay on matrices, none on norms); betas `(0.9, 0.95)`.
- Linear warmup followed by cosine decay.
- Gradient clipping, bf16 autocast on CUDA, pin-memory data loading, seeded runs.
- Periodic validation on assistant-token loss, best-checkpoint selection, early stopping.
- Writes `runs/<name>/metrics.jsonl`, self-contained `checkpoints/<name>/{best,latest}.pt`, and a committed `reports/training_<name>.json` summary with hardware, config, curves and timing.

## 6. Sampling and local demo

`basisllm/generate.py` implements temperature, top-k, top-p, repetition penalty and seeded sampling with a KV cache. Special tokens other than `<|end|>` are suppressed. `app.py` wraps the model in a local Gradio interface; it is single-turn and explicitly labelled as a proof of concept.

## 7. What is genuinely from scratch?

- **From scratch:** data cleaning and prompt construction, BPE tokenizer, Transformer architecture, training loop, loss masking, KV-cache sampling and demo.
- **Standard building blocks:** PyTorch tensors, autograd, `nn.Linear`/`nn.Embedding`, `F.scaled_dot_product_attention`, AdamW and Gradio for the UI.
- **Not used:** pre-trained language models, Hugging Face `transformers`, `tokenizers`, `accelerate`, `peft`, or external LLM APIs.
