"""Local demo: retrieval-grounded SAP Basis helper + separate experimental tiny-LLM panel.

Layout A:
  * Primary answer: deterministic, citation-backed answer composed from curated Basis cards
    and/or local dataset excerpts via BM25 retrieval. No LLM-generated facts.
  * Secondary panel: the from-scratch tiny LLM note, clearly labelled experimental/unverified
    and never used to construct or modify the grounded answer.

Usage:
    python app.py
    python app.py --checkpoint checkpoints/mini/best.pt --port 7860
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import gradio as gr
import torch

from basisllm.generate import generate_answer, load_checkpoint
from basisllm.model import count_parameters
from basisllm.retrieval import Retriever, format_sources_markdown

ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = os.environ.get("BASISLLM_CHECKPOINT", "checkpoints/mini/best.pt")

CHECKPOINT_CHOICES = {
    "mini v2 — 5.34M params (default)": "checkpoints/mini/best.pt",
    "base v2 — 7.87M params": "checkpoints/base/best.pt",
}

EXAMPLES = [
    "My background job was cancelled in SM37. What should I check first?",
    "SM59 RFC connection test fails after a password change",
    "Transport import in STMS fails with return code 8",
    "No free work processes and users are waiting in the dispatcher queue",
    "SU53 shows a missing authorization object",
    "HANA memory usage is at 90% and alerts are firing",
]

CSS = """
.gradio-container {max-width: 1180px !important; margin: 0 auto !important;}
#hero {padding: 22px 26px; border-radius: 16px; background: linear-gradient(135deg, #0f2a4a 0%, #124e78 55%, #0f766e 100%); color: #f8fafc;}
#hero h1 {margin: 0 0 6px 0; font-size: 2rem; font-weight: 700; color: #ffffff !important;}
#hero p {margin: 0; color: #dbeafe !important; font-size: 1.02rem;}
#disclaimer {padding: 12px 16px; border-radius: 12px; border: 1px solid #f59e0b; background: #fffbeb; font-size: 0.93rem;}
#disclaimer, #disclaimer * {color: #78350f !important;}
#answer-card {min-height: 320px; padding: 18px 20px; border-radius: 14px; background: rgba(255,255,255,0.04); border: 1px solid rgba(148,163,184,0.25);}
#sources-card {padding: 14px 18px; border-radius: 14px; background: rgba(15,118,110,0.08); border: 1px solid rgba(15,118,110,0.35);}
#tiny-card {padding: 14px 18px; border-radius: 14px; background: rgba(245,158,11,0.08); border: 1px solid rgba(245,158,11,0.35);}
footer {display: none !important;}
"""

_STATE: dict = {"checkpoint": None, "model": None, "tokenizer": None, "meta": None, "device": None}
_RETRIEVER: dict = {"obj": None}
_TAG_RE = re.compile(r"<(?=[A-Za-z/!?])")


def sanitize_markdown(text: str) -> str:
    """Escape tag-like HTML while preserving markdown blockquotes and lists."""
    return _TAG_RE.sub("&lt;", str(text or ""))


def get_retriever() -> Retriever:
    if _RETRIEVER["obj"] is None:
        _RETRIEVER["obj"] = Retriever(use_dataset=True)
    return _RETRIEVER["obj"]


def _pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_model_state(checkpoint: str | Path | None = None) -> dict:
    checkpoint = str(Path(checkpoint or DEFAULT_CHECKPOINT)).replace("\\", "/")
    if _STATE["model"] is not None and _STATE["checkpoint"] == checkpoint:
        return _STATE
    ckpt_path = Path(checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = ROOT / ckpt_path
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}. Train a model first (python -m basisllm.train --config configs/mini.yaml)."
        )
    device = _pick_device()
    model, tokenizer, meta = load_checkpoint(ckpt_path, device=device)
    _STATE.update({"checkpoint": checkpoint, "model": model, "tokenizer": tokenizer, "meta": meta, "device": device})
    return _STATE


# --------------------------------------------------------------------------- grounded helper
def grounded_lookup(question: str) -> tuple[str, str, str]:
    question = (question or "").strip()
    if not question:
        raise gr.Error("Please enter a SAP Basis question (include a tcode or error text if you can).")
    retriever = get_retriever()
    result = retriever.answer(question)
    answer_md = sanitize_markdown(result["answer_markdown"])
    sources_md = sanitize_markdown(format_sources_markdown(result))
    status = (
        f"**Mode:** retrieval-grounded, deterministic (no LLM-generated facts) · "
        f"**Confidence:** {result['confidence']} · "
        f"**Index:** {retriever.curated_count} curated cards + {retriever.dataset_count:,} local dataset sections"
    )
    if not result["grounded"]:
        status += " · **No answer composed — the helper does not guess.**"
    return answer_md, sources_md, status


# --------------------------------------------------------------------------- tiny LLM panel
def tiny_model_note(
    question: str,
    checkpoint_choice: str,
    temperature: float,
    top_p: float,
    top_k: int,
    max_new_tokens: int,
    seed: int,
) -> tuple[str, str]:
    question = (question or "").strip()
    if not question:
        raise gr.Error("Enter a question first (or pick an example and press Get grounded answer).")
    checkpoint = CHECKPOINT_CHOICES.get(checkpoint_choice or "", DEFAULT_CHECKPOINT)
    try:
        state = get_model_state(checkpoint)
    except FileNotFoundError as exc:
        raise gr.Error(str(exc)) from exc
    text = generate_answer(
        state["model"],
        state["tokenizer"],
        question,
        max_new_tokens=int(max_new_tokens),
        temperature=float(temperature),
        top_k=int(top_k),
        top_p=float(top_p),
        seed=int(seed),
        device=state["device"],
    )
    if not text:
        text = "(The tiny model produced an empty answer.)"
    meta = state["meta"]
    note = "### Experimental tiny-LLM note\n\n> **Unverified model output.** This text is generated by the from-scratch model, is not retrieved or fact-checked, and is **not** part of the grounded answer above.\n\n" + sanitize_markdown(text)
    status = (
        f"**Checkpoint:** `{Path(state['checkpoint']).as_posix()}` · **Device:** {state['device']} · "
        f"**Step:** {meta.get('step', '?')} · **Best val loss:** {float(meta.get('val_loss', float('nan'))):.4f} · "
        f"**Params:** {count_parameters(state['model']) / 1e6:.2f}M"
    )
    return note, status


def build_demo(default_checkpoint: str = DEFAULT_CHECKPOINT) -> gr.Blocks:
    with gr.Blocks(title="BasisMini — Retrieval-Grounded SAP Basis Helper + Tiny LLM PoC") as demo:
        gr.HTML(
            """
            <div id="hero">
              <h1>BasisMini</h1>
              <p><strong>Retrieval-grounded SAP Basis helper</strong> — cited guidance from curated Basis cards and local dataset sections.
              A from-scratch tiny LLM proof of concept runs separately in the experimental panel below.</p>
            </div>
            """
        )
        gr.HTML(
            """
            <div id="disclaimer">
              <strong>Proof of concept only.</strong> The main answer is composed deterministically from retrieved local reference material and shows its sources.
              It is generic guidance, not a substitute for official SAP documentation, SAP Notes or your change-control process.
              The experimental tiny-LLM box is unverified and never contributes facts to the main answer. Not affiliated with or endorsed by SAP SE.
            </div>
            """
        )
        with gr.Row():
            with gr.Column(scale=5):
                question = gr.Textbox(
                    label="SAP Basis question",
                    placeholder="e.g. My background job was cancelled in SM37. What should I check first?",
                    lines=3,
                )
                example_dropdown = gr.Dropdown(
                    choices=EXAMPLES,
                    value=None,
                    label="Example questions (select to fill the question)",
                )
                lookup_btn = gr.Button("Get grounded answer", variant="primary")
            with gr.Column(scale=7):
                gr.Markdown("### Grounded answer")
                answer = gr.Markdown(
                    "Ask a question or pick an example, then press **Get grounded answer**. "
                    "The answer will cite the curated card and/or local dataset section it was built from.",
                    elem_id="answer-card",
                )
                status = gr.Markdown("")

        with gr.Row():
            with gr.Column(scale=12):
                gr.Markdown("### Retrieved sources")
                sources_out = gr.Markdown("_Sources will appear here after a lookup._", elem_id="sources-card")

        example_dropdown.change(lambda choice: choice or "", inputs=[example_dropdown], outputs=[question])
        lookup_btn.click(grounded_lookup, inputs=[question], outputs=[answer, sources_out, status])
        question.submit(grounded_lookup, inputs=[question], outputs=[answer, sources_out, status])

        with gr.Accordion("Experimental: from-scratch tiny LLM note (unverified — not used in the grounded answer)", open=False):
            gr.Markdown(
                "This panel runs our 5–8M-parameter from-scratch GPT retrained on the full cleaned dataset (no length cap) "
                "plus 1,693 synthetic Q&A pairs. It is here as the language-model engineering PoC and is deliberately kept "
                "separate from the grounded answer above. Expect rough or wrong output."
            )
            tiny_choice = gr.Dropdown(
                choices=list(CHECKPOINT_CHOICES.keys()),
                value=list(CHECKPOINT_CHOICES.keys())[0],
                label="From-scratch checkpoint",
            )
            with gr.Row():
                tiny_temperature = gr.Slider(0.1, 1.3, value=0.6, step=0.05, label="Temperature")
                tiny_top_p = gr.Slider(0.3, 1.0, value=0.9, step=0.05, label="Top-p")
            with gr.Row():
                tiny_top_k = gr.Slider(0, 100, value=40, step=5, label="Top-k (0 = off)")
                tiny_max_tokens = gr.Slider(32, 320, value=160, step=16, label="Max new tokens")
            tiny_seed = gr.Number(value=42, precision=0, label="Seed")
            tiny_btn = gr.Button("Generate tiny-LLM note (uses the question box above)")
            tiny_out = gr.Markdown(
                "_No tiny-LLM note generated yet. It will be clearly marked experimental and unverified._",
                elem_id="tiny-card",
            )
            tiny_status = gr.Markdown("")
            tiny_btn.click(
                tiny_model_note,
                inputs=[question, tiny_choice, tiny_temperature, tiny_top_p, tiny_top_k, tiny_max_tokens, tiny_seed],
                outputs=[tiny_out, tiny_status],
            )

        with gr.Accordion("How this works", open=False):
            gr.Markdown(
                """
                - **Grounded answer (primary):** BM25 retrieval over **26 original curated SAP Basis troubleshooting cards** and the **cleaned local dataset sections**.
                  A deterministic composer renders the best-matching card's likely causes, checks, next steps, cautions and escalation criteria with a citation such as `[KB-13]`.
                  When no curated card matches well enough, it either extracts labelled snippets from a strongly matching local dataset section (`[DS:row_00045]`) or returns **“No reliable match”** — it never invents an answer.
                - **Sources:** the retrieved items with scores and excerpts. Dataset excerpts are local-only and are not redistributed in the repository.
                - **Tiny LLM (experimental):** decoder-only GPT implemented from scratch (byte-level BPE tokenizer, RoPE, RMSNorm, SwiGLU, tied embeddings, KV-cache sampler), trained locally on this 8 GB NVIDIA GPU.
                - **Not affiliated with or endorsed by SAP SE.**
                """
            )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local BasisMini demo.")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create a temporary public Gradio link (not recommended for this dataset).")
    args = parser.parse_args()
    demo = build_demo(args.checkpoint)
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_error=True,
        theme=gr.themes.Soft(),
        css=CSS,
    )


if __name__ == "__main__":
    main()
