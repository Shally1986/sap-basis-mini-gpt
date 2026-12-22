"""Local Gradio demo for BasisMini.

Usage:
    python app.py
    python app.py --checkpoint checkpoints/base/best.pt --port 7860
"""

from __future__ import annotations

import argparse
import html
import os
from pathlib import Path

import gradio as gr
import torch

from basisllm.generate import generate_answer, load_checkpoint
from basisllm.model import count_parameters

ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = os.environ.get("BASISLLM_CHECKPOINT", "checkpoints/mini/best.pt")

CHECKPOINT_CHOICES = {
    "mini — 5.3M params (default, fast)": "checkpoints/mini/best.pt",
    "base — 7.9M params (best held-out loss)": "checkpoints/base/best.pt",
}

EXAMPLES = [
    "How do I handle HANA System Replication?",
    "How do I analyze expensive SQL statements in SAP HANA?",
    "How do I analyze CPU related issues in SAP HANA?",
    "SAP Basis troubleshooting: Memory Information in SAP HANA Cockpit",
    "SAP Basis troubleshooting: Memory Problems",
    "How do I handle memory leaks in SAP HANA?",
]

CSS = """
.gradio-container {max-width: 1080px !important; margin: 0 auto !important;}
#hero {padding: 22px 26px; border-radius: 16px; background: linear-gradient(135deg, #0f2a4a 0%, #124e78 55%, #0f766e 100%); color: #f8fafc;}
#hero h1 {margin: 0 0 6px 0; font-size: 2rem; font-weight: 700; color: #ffffff;}
#hero p {margin: 0; color: #dbeafe; font-size: 1.02rem;}
#disclaimer {padding: 12px 16px; border-radius: 12px; border: 1px solid #f59e0b; background: #fffbeb; font-size: 0.93rem;}
#disclaimer, #disclaimer * {color: #78350f !important;}
#answer-card {min-height: 300px; padding: 18px 20px; border-radius: 14px; background: rgba(255,255,255,0.04); border: 1px solid rgba(148,163,184,0.25);}
footer {display: none !important;}
"""

_STATE: dict = {"checkpoint": None, "model": None, "tokenizer": None, "meta": None, "device": None}


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_state(checkpoint: str | Path | None = None):
    checkpoint = str(Path(checkpoint or DEFAULT_CHECKPOINT))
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
    _STATE.update(
        {
            "checkpoint": checkpoint,
            "model": model,
            "tokenizer": tokenizer,
            "meta": meta,
            "device": device,
        }
    )
    return _STATE


def answer_question(
    question: str,
    temperature: float,
    top_p: float,
    top_k: int,
    max_new_tokens: int,
    seed: int,
    checkpoint_choice: str | None = None,
) -> tuple[str, str]:
    question = (question or "").strip()
    if not question:
        raise gr.Error("Please enter a SAP Basis topic or question.")
    checkpoint = CHECKPOINT_CHOICES.get(checkpoint_choice or "", checkpoint_choice or DEFAULT_CHECKPOINT)
    try:
        state = get_state(checkpoint)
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
        text = "(The model produced an empty answer. Try a different prompt or temperature.)"
    safe_md = html.escape(text).replace("\n", "  \n")
    meta = state["meta"]
    status = (
        f"**Checkpoint:** `{Path(state['checkpoint']).as_posix()}` · "
        f"**Device:** {state['device']} · **Step:** {meta.get('step', '?')} · "
        f"**Best val loss:** {float(meta.get('val_loss', float('nan'))):.4f} · "
        f"**Params:** {count_parameters(state['model']) / 1e6:.2f}M"
    )
    return safe_md, status


def _default_checkpoint_label(default_checkpoint: str) -> str:
    for label, path in CHECKPOINT_CHOICES.items():
        if Path(path).as_posix() == Path(default_checkpoint).as_posix():
            return label
    return next(iter(CHECKPOINT_CHOICES))


def build_demo(default_checkpoint: str = DEFAULT_CHECKPOINT) -> gr.Blocks:
    with gr.Blocks(title="BasisMini — From-Scratch SAP Basis LLM PoC") as demo:
        gr.HTML(
            """
            <div id="hero">
              <h1>BasisMini</h1>
              <p>A tiny GPT built completely from scratch — tokenizer, Transformer, training loop and sampler — running locally on a local GPU.</p>
            </div>
            """
        )
        gr.HTML(
            """
            <div id="disclaimer">
              <strong>Proof of concept only.</strong> This small model was trained on a limited research dataset.
              Generated answers may be incomplete, outdated or wrong. Verify every step against official SAP documentation,
              SAP Notes and your change-control process before acting on it. Not affiliated with or endorsed by SAP SE.
            </div>
            """
        )
        with gr.Row():
            with gr.Column(scale=5):
                question = gr.Textbox(
                    label="SAP Basis topic or question",
                    placeholder="e.g. How do I troubleshoot a cancelled background job?",
                    lines=3,
                )
                with gr.Accordion("Model and decoding settings", open=False):
                    checkpoint = gr.Dropdown(
                        choices=list(CHECKPOINT_CHOICES.keys()),
                        value=_default_checkpoint_label(default_checkpoint),
                        label="Checkpoint",
                    )
                    with gr.Row():
                        temperature = gr.Slider(0.1, 1.5, value=0.6, step=0.05, label="Temperature")
                        top_p = gr.Slider(0.3, 1.0, value=0.9, step=0.05, label="Top-p")
                    with gr.Row():
                        top_k = gr.Slider(0, 100, value=40, step=5, label="Top-k (0 = off)")
                        max_new_tokens = gr.Slider(32, 400, value=180, step=16, label="Max new tokens")
                    seed = gr.Number(value=42, precision=0, label="Seed")
                generate_btn = gr.Button("Generate answer", variant="primary")
                example_dropdown = gr.Dropdown(
                    choices=EXAMPLES,
                    value=None,
                    label="Example prompts (select to fill the question)",
                )
                example_dropdown.change(lambda choice: choice or "", inputs=[example_dropdown], outputs=[question])
            with gr.Column(scale=7):
                gr.Markdown("### Model answer")
                answer = gr.Markdown(
                    "Ask a question or pick an example prompt, then press **Generate answer**.",
                    elem_id="answer-card",
                )
                status = gr.Markdown("")

        generate_btn.click(
            answer_question,
            inputs=[question, temperature, top_p, top_k, max_new_tokens, seed, checkpoint],
            outputs=[answer, status],
        )
        question.submit(
            answer_question,
            inputs=[question, temperature, top_p, top_k, max_new_tokens, seed, checkpoint],
            outputs=[answer, status],
        )

        with gr.Accordion("About this local proof of concept", open=False):
            gr.Markdown(
                """
                - **Model:** decoder-only Transformer with RMSNorm, RoPE, SwiGLU, causal self-attention and tied embeddings.
                - **Tokenizer:** byte-level BPE trained from scratch on the local training split.
                - **Training:** PyTorch primitives only (no `transformers`, no pre-trained weights), mixed precision on the local 8 GB NVIDIA GPU.
                - **Data:** a small cleaned slice of the public Hugging Face dataset `orkungedik/SAP-basis-dataset`; raw data is not redistributed here.
                - **Task:** single-turn, guide-style continuation for SAP Basis / HANA troubleshooting topics. It is not a general chatbot and has no live access to SAP Notes.
                """
            )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local BasisMini Gradio demo.")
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
