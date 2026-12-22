---
title: BasisMini — Grounded SAP Basis Helper
emoji: 🧭
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Cited SAP Basis troubleshooting from curated cards
---

# BasisMini — Retrieval-Grounded SAP Basis Helper (public-safe static Space)

Fully client-side demo of the BasisMini proof of concept. No backend, no PyTorch, no cookies, no network calls after the static files load.

- **Primary answer path:** pure-JavaScript BM25 retrieval over 26 original, MIT-licensed curated SAP Basis troubleshooting cards + deterministic, cited answer composer.
- **No LLM-generated facts:** if no card matches confidently, the helper returns **“No reliable match”** rather than guessing.
- **Public-safe scope:** no local Hugging Face dataset excerpts and no dataset-trained model weights are included in this Space. The full local version (retrieval + curated KB + local dataset excerpts + retrained from-scratch tiny LLM panel, reports, docs and deck) is at:
  **https://github.com/Shally1986/sap-basis-mini-gpt**

## Files

| File | Purpose |
|---|---|
| `index.html` | Page structure and content |
| `styles.css` | Responsive dark theme, no external assets |
| `grounding.js` | BM25 index, confidence gates, deterministic composer, markdown-safe helpers |
| `app.js` | UI logic, example selector, small safe markdown renderer |
| `kb_data.js` | Generated from `basis_kb.yaml` (26 cards) by `scripts/sync_public_space.py` |
| `basis_kb.yaml` | Source copy of the curated cards (MIT) |

## Runtime

Static HTML/CSS/JS served by Hugging Face Static Spaces (free). Runs entirely in the visitor's browser; no GPU/CPU backend is needed.

## Disclaimer

Proof of concept only. Generic guidance for study/demonstration; verify against official SAP documentation, SAP Notes and your change-control process. Not affiliated with or endorsed by SAP SE. SAP and SAP Basis are trademarks of SAP SE.
