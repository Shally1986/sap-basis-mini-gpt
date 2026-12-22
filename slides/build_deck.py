"""Build the BasisMini process deck from live reports, figures and screenshots.

Usage:
    .venv\\Scripts\\python.exe slides\\build_deck.py
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
OUT = ROOT / "slides" / "SAP_Basis_Mini_GPT_PoC.pptx"
REPO_URL = "https://github.com/Shally1986/sap-basis-mini-gpt"

# Palette
NAVY = RGBColor(0x0B, 0x1F, 0x33)
NAVY_SOFT = RGBColor(0x12, 0x32, 0x4F)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
TEAL_LIGHT = RGBColor(0xCC, 0xFB, 0xF1)
AMBER = RGBColor(0xF5, 0x9E, 0x0B)
AMBER_LIGHT = RGBColor(0xFE, 0xF3, 0xC7)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
BLUE_LIGHT = RGBColor(0xDB, 0xEA, 0xFE)
BG = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEXT = RGBColor(0x0F, 0x17, 0x2A)
MUTED = RGBColor(0x47, 0x55, 0x69)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
ROW_ALT = RGBColor(0xF1, 0xF5, 0xF9)
RED = RGBColor(0xB9, 0x1C, 0x1C)

FONT = "Segoe UI"
SLIDE_W = 13.333
SLIDE_H = 7.5


def load_json(name: str) -> dict:
    with open(REPORTS / name, encoding="utf-8") as f:
        return json.load(f)


def add_text(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    size: float = 16,
    color: RGBColor = TEXT,
    bold: bool = False,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
    font: str = FONT,
    italic: bool = False,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return box


def add_bullets(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    items,
    size: float = 16,
    color: RGBColor = TEXT,
    accent: RGBColor = TEAL,
    space_after: float = 7,
    line_spacing: float = 1.02,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    first = True
    for item in items:
        if isinstance(item, tuple):
            level, text = item
        else:
            level, text = 0, item
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        bullet = "•  " if level == 0 else "–  "
        prefix = "" if level == 0 else "      "
        rb = p.add_run()
        rb.text = prefix + bullet
        rb.font.name = FONT
        rb.font.size = Pt(size if level == 0 else size - 1.5)
        rb.font.bold = True
        rb.font.color.rgb = accent if level == 0 else MUTED
        rt = p.add_run()
        rt.text = str(text)
        rt.font.name = FONT
        rt.font.size = Pt(size if level == 0 else size - 1.5)
        rt.font.color.rgb = color if level == 0 else MUTED
        rt.font.bold = bool(level == 1 and str(text).strip().endswith(":"))
    return box


def add_rect(slide, x, y, w, h, fill: RGBColor, line: RGBColor | None = None, rounded: bool = False, radius: float = 0.08):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(1)
    if rounded:
        try:
            shape.adjustments[0] = radius
        except Exception:
            pass
    shape.shadow.inherit = False
    if shape.has_text_frame:
        shape.text_frame.text = ""
    return shape


def add_card(slide, x, y, w, h, title, lines, accent=TEAL, title_size=17, body_size=13, fill=WHITE, title_color=TEXT):
    card = add_rect(slide, x, y, w, h, fill, BORDER, rounded=True, radius=0.06)
    add_rect(slide, x, y, 0.08, h, accent, rounded=False)
    add_text(slide, x + 0.25, y + 0.16, w - 0.45, 0.4, title, size=title_size, color=title_color, bold=True)
    if lines:
        add_bullets(
            slide,
            x + 0.25,
            y + 0.68,
            w - 0.45,
            h - 0.82,
            lines,
            size=body_size,
            accent=accent,
            space_after=5,
        )
    return card


def add_table(slide, x, y, w, h, data, col_widths=None, font_size=12.5, header_size=12.5, row_height=0.36, align_center=True):
    rows = len(data)
    cols = len(data[0])
    table_shape = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(h))
    table = table_shape.table
    if col_widths:
        total = sum(col_widths)
        for i, cw in enumerate(col_widths):
            table.columns[i].width = Inches(w * cw / total)
    for r in range(rows):
        table.rows[r].height = Inches(row_height if r > 0 else row_height + 0.04)
        for c in range(cols):
            cell = table.cell(r, c)
            cell.text = ""
            tf = cell.text_frame
            tf.word_wrap = True
            tf.margin_left = Inches(0.08)
            tf.margin_right = Inches(0.06)
            tf.margin_top = Inches(0.03)
            tf.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if (align_center and c > 0) else PP_ALIGN.LEFT
            run = p.add_run()
            run.text = str(data[r][c])
            run.font.name = FONT
            run.font.size = Pt(header_size if r == 0 else font_size)
            run.font.bold = r == 0 or c == 0
            run.font.color.rgb = WHITE if r == 0 else TEXT
            if r == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = NAVY
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE if r % 2 == 1 else ROW_ALT
    return table


def add_stat_tile(slide, x, y, w, h, value, label, accent=TEAL, value_size=28, label_size=12):
    add_rect(slide, x, y, w, h, WHITE, BORDER, rounded=True, radius=0.08)
    add_rect(slide, x, y, w, 0.07, accent)
    add_text(slide, x + 0.16, y + 0.2, w - 0.32, 0.55, value, size=value_size, color=accent, bold=True)
    add_text(slide, x + 0.16, y + h - 0.52, w - 0.32, 0.42, label, size=label_size, color=MUTED)


def add_image_fit(slide, image_path: Path, x, y, w, h, border: bool = False):
    with Image.open(image_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    box_aspect = w / h
    if aspect >= box_aspect:
        width = w
        height = w / aspect
    else:
        height = h
        width = h * aspect
    left = x + (w - width) / 2
    top = y + (h - height) / 2
    if border:
        add_rect(slide, left - 0.05, top - 0.05, width + 0.1, height + 0.1, WHITE, BORDER, rounded=False)
    pic = slide.shapes.add_picture(str(image_path), Inches(left), Inches(top), Inches(width), Inches(height))
    return pic


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def base_slide(prs: Presentation, kicker: str, title: str, page: int, total: int = 15):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = BG
    add_rect(slide, 0, 0, SLIDE_W, 0.09, TEAL)
    add_text(slide, 0.55, 0.32, 11.5, 0.3, kicker.upper(), size=11.5, color=TEAL, bold=True)
    add_text(slide, 0.55, 0.62, 12.2, 0.62, title, size=27, color=NAVY, bold=True)
    add_text(slide, 0.55, 7.12, 8.5, 0.25, "BasisMini  ·  From-scratch local LLM proof of concept  ·  2026", size=9.5, color=MUTED)
    add_text(slide, 12.15, 7.12, 0.65, 0.25, f"{page:02d}/{total}", size=9.5, color=MUTED, align=PP_ALIGN.RIGHT)
    return slide


def build() -> None:
    summary = load_json("summary.json")
    data = load_json("data_stats.json")
    tokenizer = load_json("tokenizer_stats.json")
    mini = summary["training"]["mini"]
    base = summary["training"]["base"]
    ev_mini = summary["evaluation"]["mini"]["splits"]
    ev_base = summary["evaluation"]["base"]["splits"]

    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)

    # ------------------------------------------------------------------ 1 Title
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = NAVY
    add_rect(slide, 0, 0, 0.18, SLIDE_H, TEAL)
    add_rect(slide, 9.35, 0.0, 3.98, 7.5, NAVY_SOFT)
    add_rect(slide, 9.35, 0.0, 0.08, 7.5, AMBER)
    add_text(slide, 0.8, 0.9, 8.0, 0.35, "PROOF OF CONCEPT  ·  DECEMBER 2026", size=13, color=RGBColor(0x5E, 0xEA, 0xD4), bold=True)
    add_text(slide, 0.72, 1.45, 8.5, 1.25, "BasisMini", size=68, color=WHITE, bold=True)
    add_text(slide, 0.8, 2.85, 8.3, 1.2, "Building a small LLM from scratch on a single GPU", size=30, color=WHITE, bold=False)
    add_rect(slide, 0.82, 4.18, 1.6, 0.07, AMBER)
    add_text(
        slide,
        0.8,
        4.45,
        8.1,
        1.3,
        "A from-scratch byte-level BPE tokenizer, decoder-only Transformer, training loop, sampler and local demo — trained on a local GPU using a real (and messy) SAP-themed Hugging Face dataset.",
        size=16,
        color=RGBColor(0xCB, 0xD5, 0xE1),
    )
    add_text(slide, 0.8, 6.55, 8.3, 0.4, "code + docs + deck", size=11, color=RGBColor(0x94, 0xA3, 0xB8))
    # Right panel facts
    facts = [
        ("2", "models trained: 5.3M & 7.9M params"),
        ("~2.1M", "training tokens from 3,456 cleaned sections"),
        ("20.40", "best validation perplexity (base)"),
        ("18.18", "held-out test perplexity (base)"),
        ("2–3 min", "training time per model on 8 GB NVIDIA GPU"),
    ]
    y = 1.0
    for value, label in facts:
        add_text(slide, 9.8, y, 3.0, 0.55, value, size=30, color=AMBER, bold=True)
        add_text(slide, 9.8, y + 0.55, 3.0, 0.5, label, size=11.5, color=RGBColor(0xCB, 0xD5, 0xE1))
        y += 1.2
    set_notes(
        slide,
        "Welcome. This deck documents an end-to-end proof of concept: building a small language model completely from scratch on a single GPU. "
        "We cover the goal, the hardware, the dataset audit, the tokenizer, the model and training loop, results, what the demo actually produces, limitations and next steps.",
    )

    # ------------------------------------------------------------------ 2 Goal
    slide = base_slide(prs, "01 · Goal", "The question: can we build an LLM locally, from scratch?", 2)
    add_card(slide, 0.55, 1.55, 3.95, 3.55, "Goal", [
        "Build every layer ourselves: data pipeline, tokenizer, Transformer, training loop, sampler, UI",
        "Prove the whole loop runs on a single GPU",
        "Use a real SAP-themed Hugging Face dataset",
        "Commit reproducible code, docs and evidence to GitHub",
    ], accent=TEAL, body_size=14)
    add_card(slide, 4.7, 1.55, 3.95, 3.55, "Constraints", [
        "8 GB NVIDIA GPU",
        "Raw data and weights stay local (PII / provenance)",
        "Small model and short training time",
        "No pre-trained weights, no transformers, no external LLM APIs",
    ], accent=BLUE, body_size=14)
    add_card(slide, 8.85, 1.55, 3.93, 3.55, "Definition of done", [
        "Validation loss falls clearly from random",
        "Held-out perplexity measured for two model sizes",
        "Local chat demo answers in SAP-style formatting",
        "Tests, lint, CI, documentation and a process deck",
    ], accent=AMBER, body_size=14)
    add_rect(slide, 0.55, 5.45, 12.23, 1.2, NAVY, rounded=True, radius=0.08)
    add_text(slide, 0.85, 5.62, 11.7, 0.4, "Explicitly out of scope", size=16, color=AMBER, bold=True)
    add_text(
        slide, 0.85, 6.02, 11.7, 0.45,
        "Production SAP advice  ·  factuality guarantees  ·  SAP Note verification  ·  public hosting of models trained on this dataset",
        size=13.5, color=WHITE,
    )
    set_notes(
        slide,
        "The goal was deliberately narrow: prove that the complete LLM stack can be built locally from scratch. "
        "That means writing the tokenizer, model, training loop and sampler ourselves and using only PyTorch primitives. "
        "We also set guardrails: raw data and checkpoints stay local, and this is not a production SAP assistant.",
    )

    # ------------------------------------------------------------------ 3 Environment
    slide = base_slide(prs, "02 · Setup", "Hardware and environment", 3)
    env_rows = [
        ["Component", "Value"],
        ["CPU", "-"],
        ["RAM", "-"],
        ["GPU", "8 GB NVIDIA GPU"],
        ["OS", "-"],
        ["Python", "3.12.15 (uv-managed, workspace .python/)"],
        ["PyTorch / CUDA", "2.16.0+cu132 · CUDA 13.2 runtime"],
        ["Other tools", "Gradio 6.34 · pandas 3.1 · python-pptx 1.0.2"],
    ]
    add_table(slide, 0.55, 1.6, 6.55, 4.55, env_rows, col_widths=[1.6, 4.0], font_size=12.5, row_height=0.47)
    add_card(slide, 7.4, 1.6, 5.38, 2.2, "Workspace-local installation", [
        "All Python packages live in .venv/ under the workspace",
        "uv-managed Python, uv caches and datasets stay inside the workspace and are gitignored",
        "Only GitHub CLI was a system-level install (winget)",
    ], accent=TEAL, body_size=13)
    add_card(slide, 7.4, 4.0, 5.38, 2.15, "Verified before training", [
        "torch.cuda.is_available() = True; bf16 matmul OK",
        "GPU memory check passed",
        "pytest 11/11 and ruff clean at bootstrap",
    ], accent=BLUE, body_size=13)
    add_text(slide, 0.55, 6.45, 12.2, 0.35, "Note: no CUDA toolkit, WSL or Docker was needed — the PyTorch wheel bundles CUDA runtime libraries.", size=11.5, color=MUTED, italic=True)
    set_notes(
        slide,
        "Training used a single 8 GB NVIDIA GPU. "
        "We installed everything project-related inside the workspace: Python 3.12, PyTorch 2.16 with CUDA 13.2 wheels, Gradio and the rest. "
        "The only system-level tool was GitHub CLI. We verified CUDA and bf16 matmul before writing training code.",
    )

    # ------------------------------------------------------------------ 4 Dataset
    slide = base_slide(prs, "03 · Data audit", "The dataset: useful, but messier than its name", 4)
    add_stat_tile(slide, 0.55, 1.55, 2.55, 1.3, f"{data['source_rows']:,}", "source rows in parquet", accent=TEAL, value_size=30)
    add_stat_tile(slide, 3.24, 1.55, 2.55, 1.3, "4.1 MB", "one parquet shard (header + content)", accent=BLUE, value_size=26)
    add_stat_tile(slide, 5.93, 1.55, 2.55, 1.3, "2 cols", "header · content", accent=AMBER, value_size=26)
    add_text(slide, 0.55, 3.1, 7.95, 0.4, "What the audit found", size=19, color=NAVY, bold=True)
    add_bullets(slide, 0.55, 3.6, 7.9, 2.85, [
        "orkungedik/SAP-basis-dataset @ revision e296c1d8 — tagged apache-2.0 by uploader; underlying text provenance unverified",
        "A mixed collection: HANA troubleshooting/performance chapters alongside SAP BTP/Cloud, S/4HANA security and other guides",
        "Section numbers restart across documents — the same number prefix can be unrelated content",
        "parquet itself contains real contact-list rows (names, emails, phones) → PII scan and drop",
        "trans.csv (~12.5k lines of transaction codes + real contacts) was deliberately never downloaded",
    ], size=14, space_after=7)
    add_card(slide, 8.75, 1.55, 4.03, 4.9, "Dataset card facts", [
        "Current revision: 3,931 rows — not the 771-row Q&A shape from older viewer snippets",
        "Raw data is never committed",
        "Cleaned data and checkpoints stay local; repo is public code-only",
        "SAP docs are copyrighted; no public model hosting on this corpus",
        "SAP and SAP Basis are trademarks of SAP SE",
    ], accent=RED, body_size=13)
    set_notes(
        slide,
        "The Hugging Face dataset was the starting point. We audited it live and found it is not a clean SAP Basis troubleshooting corpus. "
        "It mixes several SAP guides, restarts numbering across documents, includes contact lists with personal data inside the parquet, and ships a trans.csv with transaction codes and contact details. "
        "We excluded trans.csv completely, drop PII rows, keep raw data local, and treat this strictly as a proof of concept.",
    )

    # ------------------------------------------------------------------ 5 Cleaning & splits
    slide = base_slide(prs, "04 · Data pipeline", "Cleaning, PII handling and group-aware splits", 5)
    funnel = [
        ["Stage", "Rows"],
        ["Source parquet", f"{data['source_rows']:,}"],
        ["Drop short (<80 chars)", f"− {data['dropped_short']}"],
        ["Drop huge (>12,000 chars)", f"− {data['dropped_too_long']}"],
        ["Drop PII / contact rows", f"− {data['dropped_pii']}"],
        ["Drop exact duplicates", f"− {data['dropped_duplicate']}"],
        ["Kept after cleaning", f"{data['rows_after_cleaning']:,}"],
    ]
    add_table(slide, 0.55, 1.55, 4.35, 3.3, funnel, col_widths=[2.9, 1.0], font_size=12.5, row_height=0.4)
    add_bullets(slide, 0.55, 5.05, 4.4, 1.7, [
        ("PII matches: 91 email, 79 phone (some rows both)"),
        ("Splits by whole section groups, e.g. 3.1.5"),
        ("Train 2,765 · Val 346 · Test 345  (80 / 10 / 10)"),
    ], size=12.5, space_after=4)
    add_image_fit(slide, FIGURES / "data_overview.png", 5.1, 1.5, 7.75, 4.75, border=True)
    add_text(slide, 5.2, 6.38, 7.6, 0.35, "Largest section groups and the final split. Processed JSONL and plots are regenerated by scripts/prepare_data.py.", size=10.5, color=MUTED)
    set_notes(
        slide,
        "Cleaning turned 3,931 rows into 3,456 usable sections. We dropped short fragments, giant reference-table dumps, PII rows and duplicates. "
        "The split is group-aware: all sections sharing the first three numbering levels stay in one split, so validation and test contain unseen section groups. "
        "The class distribution is 80/10/10 by rows. Raw and processed data never enter Git.",
    )

    # ------------------------------------------------------------------ 6 Tokenizer
    slide = base_slide(prs, "05 · Tokenizer", "Tokenizer: byte-level BPE from scratch", 6)
    add_bullets(slide, 0.55, 1.6, 6.9, 4.9, [
        "Pre-tokenise text, map UTF-8 bytes to printable Unicode characters (lossless for any input)",
        "Learn merges by weighted pair frequency using a pair-count table, inverted index and heap",
        "Reserve 5 chat special tokens + 256 byte tokens, then 1,787 learned merges",
        "Encode applies merges by rank; decode reverses the byte mapping; round-trip tests cover Unicode, markdown and code",
        "Vocabulary is saved next to every checkpoint so the demo is self-contained",
        "No Hugging Face tokenizers or SentencePiece — every merge is learned by our code",
    ], size=15, space_after=11)
    add_stat_tile(slide, 7.75, 1.6, 2.45, 1.35, f"{tokenizer['vocab_size']:,}", "vocabulary size", accent=TEAL, value_size=30)
    add_stat_tile(slide, 10.33, 1.6, 2.45, 1.35, f"{tokenizer['learned_merges']:,}", "learned merges", accent=BLUE, value_size=30)
    add_stat_tile(slide, 7.75, 3.13, 2.45, 1.35, f"{tokenizer['splits']['train']['chars_per_token']:.2f}", "chars per token (train)", accent=AMBER, value_size=28)
    add_stat_tile(slide, 10.33, 3.13, 2.45, 1.35, f"{tokenizer['bpe_train_seconds']} s", "BPE training time", accent=TEAL, value_size=28)
    add_stat_tile(slide, 7.75, 4.66, 2.45, 1.35, f"{tokenizer['splits']['train']['mean_tokens_per_example']:.0f}", "mean tokens / example", accent=BLUE, value_size=28)
    add_stat_tile(slide, 10.33, 4.66, 2.45, 1.35, "1,024", "context window (tokens)", accent=AMBER, value_size=28)
    add_text(slide, 7.75, 6.18, 5.0, 0.55, "p95 example length is ~2,000 tokens, so longer sections span multiple packed blocks during training.", size=10.5, color=MUTED, italic=True)
    set_notes(
        slide,
        "The tokenizer is a byte-level BPE trained from scratch in about five seconds. It has 2,048 tokens: five chat specials, 256 byte tokens and 1,787 learned merges. "
        "The compression is about 3.17 characters per token. The average training example is roughly 750 tokens, with p95 around 2,000, which is why context is 1,024 and long sections cross block boundaries.",
    )

    # ------------------------------------------------------------------ 7 Architecture
    slide = base_slide(prs, "06 · Architecture", "Model: a decoder-only GPT from primitives", 7)
    cfg_rows = [
        ["Config", "mini", "base"],
        ["Layers", "6", "4"],
        ["d_model / heads", "256 / 4", "384 / 6"],
        ["MLP hidden (SwiGLU)", "704", "1,024"],
        ["Context / vocab", "1,024 / 2,048", "1,024 / 2,048"],
        ["Parameters", "5.34M", "7.87M"],
        ["Best val ppl", f"{mini['best']['val_ppl']:.2f}", f"{base['best']['val_ppl']:.2f}"],
    ]
    add_table(slide, 0.55, 1.6, 5.6, 3.7, cfg_rows, col_widths=[2.25, 1.5, 1.5], font_size=13, row_height=0.48)
    add_card(slide, 0.55, 5.45, 5.6, 1.25, "Also built from scratch", [
        "KV-cache sampling · temperature · top-k/top-p · repetition penalty · seeded generation",
    ], accent=BLUE, body_size=12.5, title_size=15)
    add_text(slide, 6.55, 1.55, 6.2, 0.4, "One block × N layers", size=18, color=NAVY, bold=True)
    flow = [
        ("Token embedding + dropout", TEAL_LIGHT),
        ("RMSNorm → causal self-attention with RoPE (SDPA) → residual", BLUE_LIGHT),
        ("RMSNorm → SwiGLU feed-forward → residual", AMBER_LIGHT),
        ("Final RMSNorm → tied LM head → logits", TEAL_LIGHT),
    ]
    y = 2.08
    for text, fill in flow:
        add_rect(slide, 6.55, y, 6.2, 0.68, fill, BORDER, rounded=True, radius=0.12)
        add_text(slide, 6.75, y + 0.14, 5.85, 0.42, text, size=13, color=TEXT, bold=True)
        y += 0.86
    add_text(slide, 6.55, 5.6, 6.2, 0.3, "Training objective", size=16, color=NAVY, bold=True)
    add_text(slide, 6.55, 5.98, 6.2, 0.75, "Next-token cross-entropy on assistant tokens + <|end|> only. Packed 1,024-token windows; prompt/system tokens masked out.", size=13, color=TEXT)
    add_text(slide, 0.55, 6.95, 6.0, 0.25, "", size=8)
    set_notes(
        slide,
        "The model is a standard modern decoder-only Transformer implemented from primitives: RMSNorm, RoPE, causal attention through PyTorch's scaled dot-product attention, SwiGLU and tied embeddings. "
        "We compared a 5.34M-parameter six-layer mini model with a 7.87M-parameter four-layer wider base model. Both use a 1,024-token context. "
        "The training objective is cross-entropy only on assistant tokens and the end-of-turn token.",
    )

    # ------------------------------------------------------------------ 8 Training setup
    slide = base_slide(prs, "07 · Training", "Training setup and compute profile", 8)
    add_bullets(slide, 0.55, 1.6, 5.9, 4.8, [
        "AdamW (β = 0.9, 0.95), weight decay 0.1 on matrices, 0 on norms; gradient clip 1.0",
        "Linear warmup 40 steps, then cosine decay to 10% of peak LR; dropout 0.1",
        "bf16 autocast on CUDA; no CUDA toolkit required",
        "Data: 2.09M train tokens → 2,037 blocks; 1.79M assistant tokens scored (85.8%)",
        "Validation: 267.9K tokens → 262 blocks; early stopping patience 3 evaluations",
        "Best checkpoint selected by validation loss; tokenizer copied beside checkpoints",
    ], size=14.5, space_after=11)
    train_rows = [
        ["Setting", "mini", "base"],
        ["Peak LR / batch", "8e-4 / 16", "6e-4 / 12"],
        ["Steps planned", "1,280", "1,700"],
        ["Best step / epoch", "1,160 / 10", "1,020 / 6"],
        ["Tokens seen", "20.97M", "13.64M"],
        ["Wall time", f"{mini['wall_time_sec']:.1f} s", f"{base['wall_time_sec']:.1f} s"],
        ["Avg throughput", "134.3k tok/s", "109.5k tok/s"],
        ["Peak VRAM", f"{mini['peak_vram_mb']:.0f} MB", f"{base['peak_vram_mb']:.0f} MB"],
    ]
    add_table(slide, 6.75, 1.6, 6.05, 4.35, train_rows, col_widths=[2.1, 1.6, 1.6], font_size=12.5, row_height=0.45)
    add_rect(slide, 6.75, 6.1, 6.05, 0.6, AMBER_LIGHT, rounded=True, radius=0.12)
    add_text(slide, 6.9, 6.22, 5.8, 0.38, "Both runs fit under 2 GB VRAM and finished in ~2–3 minutes.", size=12.5, color=TEXT, bold=True)
    set_notes(
        slide,
        "Training is intentionally simple and transparent. We log every step, evaluate regularly, and save the best validation checkpoint. "
        "The whole experiment is tiny by modern standards: about 2.1M training tokens and 2,000–3,000 optimizer steps. "
        "Each run took roughly two to three minutes and stayed under 2 GB of GPU memory, so the expensive part of this project was data work and engineering, not compute.",
    )

    # ------------------------------------------------------------------ 9 Results
    slide = base_slide(prs, "08 · Results", "Results: base edges out mini on held-out loss", 9)
    add_stat_tile(slide, 0.55, 1.55, 2.9, 1.3, f"{ev_base['val']['perplexity']:.2f}", "best validation ppl (base)", accent=TEAL, value_size=30)
    add_stat_tile(slide, 3.6, 1.55, 2.9, 1.3, f"{ev_base['test']['perplexity']:.2f}", "held-out test ppl (base)", accent=BLUE, value_size=30)
    add_stat_tile(slide, 6.65, 1.55, 2.9, 1.3, f"{ev_mini['test']['perplexity']:.2f}", "held-out test ppl (mini)", accent=AMBER, value_size=30)
    add_stat_tile(slide, 9.7, 1.55, 3.1, 1.3, f"{base['wall_time_sec']:.0f} s", "training time (base, 8 GB NVIDIA GPU)", accent=TEAL, value_size=30)
    result_rows = [
        ["Metric", "mini", "base"],
        ["Parameters", "5.34M", "7.87M"],
        ["Best step", "1,160", "1,020"],
        ["Val loss / ppl", f"{ev_mini['val']['loss']:.4f} / {ev_mini['val']['perplexity']:.2f}", f"{ev_base['val']['loss']:.4f} / {ev_base['val']['perplexity']:.2f}"],
        ["Test loss / ppl", f"{ev_mini['test']['loss']:.4f} / {ev_mini['test']['perplexity']:.2f}", f"{ev_base['test']['loss']:.4f} / {ev_base['test']['perplexity']:.2f}"],
        ["Train time", f"{mini['wall_time_sec']:.1f} s", f"{base['wall_time_sec']:.1f} s"],
        ["Peak VRAM", f"{mini['peak_vram_mb']:.0f} MB", f"{base['peak_vram_mb']:.0f} MB"],
    ]
    add_table(slide, 0.55, 3.15, 5.8, 3.25, result_rows, col_widths=[1.7, 2.05, 2.05], font_size=12.5, row_height=0.43)
    add_image_fit(slide, FIGURES / "model_comparison.png", 6.65, 3.08, 6.12, 3.5, border=True)
    add_text(slide, 0.55, 6.55, 12.2, 0.3, "Test ppl is lower than val ppl because whole held-out section groups differ in topic mix. Metrics are assistant-token cross-entropy on unseen groups.", size=10.5, color=MUTED, italic=True)
    set_notes(
        slide,
        "Both models learn: validation loss moves from about 7.7 at initialisation to roughly 3.0. "
        "The wider 7.87M base model gets the better validation perplexity of 20.40 and test perplexity of 18.18; the mini model reaches 20.75 and 18.57. "
        "Test perplexity is lower than validation because whole section groups were held out and the splits have different topic compositions. These numbers measure fit to this corpus, not SAP expertise.",
    )

    # ------------------------------------------------------------------ 10 Curves
    slide = base_slide(prs, "09 · Training dynamics", "Learning curves: fast initial drop, then overfitting", 10)
    add_image_fit(slide, FIGURES / "training_curves.png", 0.55, 1.5, 12.23, 4.55, border=True)
    add_card(slide, 0.55, 6.2, 3.95, 0.85, "", [], accent=TEAL)
    add_text(slide, 0.82, 6.32, 3.55, 0.62, "Loss falls from ~7.7 to ~3.0 within the first few epochs", size=11.5, color=TEXT, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    add_card(slide, 4.7, 6.2, 3.95, 0.85, "", [], accent=AMBER)
    add_text(slide, 4.97, 6.32, 3.55, 0.62, "Training loss keeps dropping to ~1.6–2.0 while validation flattens → overfitting", size=11.5, color=TEXT, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    add_card(slide, 8.85, 6.2, 3.93, 0.85, "", [], accent=BLUE)
    add_text(slide, 9.12, 6.32, 3.5, 0.62, "Best checkpoints: base step 1,020 (epoch 6) · mini step 1,160 (epoch 10)", size=11.5, color=TEXT, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    set_notes(
        slide,
        "The curves tell the story clearly. Both models improve rapidly in the first epoch or two, then validation loss flattens around 3.0 while training loss continues to fall. "
        "That gap is overfitting: the dataset is small and the models start memorising. Base peaks around step 1,020 and early-stops at step 1,110; mini peaks at step 1,160.",
    )

    # ------------------------------------------------------------------ 11 Qualitative
    slide = base_slide(prs, "10 · Qualitative check", "What the model actually says", 11)
    add_image_fit(slide, FIGURES / "demo_full.png", 0.55, 1.42, 4.1, 5.6, border=True)
    add_text(slide, 5.0, 1.5, 7.8, 0.4, "It produces SAP-shaped text — not trustworthy SAP advice", size=18, color=NAVY, bold=True)
    add_card(slide, 5.0, 2.05, 3.75, 2.25, "What works", [
        "Learns the chat template and headings",
        "Uses SAP vocabulary and list/procedure structure",
        "Some HANA prompts produce plausible-looking steps",
    ], accent=TEAL, body_size=12.5, title_size=16)
    add_card(slide, 8.95, 2.05, 3.83, 2.25, "What fails", [
        "Blends HANA with BTP/Cloud guidance",
        "Repeats phrases; tables/steps can break",
        "Screenshot cites SAP Note 21592 — unverified / likely wrong",
    ], accent=RED, body_size=12.5, title_size=16)
    add_rect(slide, 5.0, 4.55, 7.78, 2.35, NAVY, rounded=True, radius=0.06)
    add_text(slide, 5.28, 4.75, 7.2, 0.4, "Other prompt examples we inspected", size=16, color=AMBER, bold=True)
    add_bullets(slide, 5.28, 5.2, 7.25, 1.55, [
        "“Explain Memory Leaks…” (mini) → repeated default-value lines",
        "“High memory usage in SAP HANA?” (base) → Cloud Foundry setup steps",
        "“Handle HANA System Replication?” (mini) → HANA-style steps, wrong note ID",
        "Unseen or generic questions get generic, sometimes irrelevant text",
    ], size=12, color=WHITE, accent=AMBER, space_after=4)
    set_notes(
        slide,
        "This is the honest qualitative picture. The model clearly learned the format of SAP guide answers: headings, procedures and SAP terminology. "
        "On the HANA System Replication prompt in the screenshot, mini produced a plausible-looking procedure — but also a fabricated or wrong SAP Note 21592. "
        "Other prompts show topic blending with BTP/Cloud, repetition and loss of coherence. That is expected at this scale and data quality, and it is why the deliverable is framed as a pipeline proof of concept.",
    )

    # ------------------------------------------------------------------ 12 Demo
    slide = base_slide(prs, "11 · Local demo", "The local demo: Gradio chat on 127.0.0.1:7860", 12)
    add_image_fit(slide, FIGURES / "demo_screenshot.png", 0.55, 1.45, 5.55, 5.35, border=True)
    add_bullets(slide, 6.5, 1.6, 6.28, 3.3, [
        "Single-turn question box + example-prompt dropdown",
        "Model selector: mini (5.34M) or base (7.87M)",
        "Decoding controls: temperature, top-p, top-k, max new tokens, seed",
        "KV-cache sampling with special-token suppression and stop at <|end|>",
        "Answer card shows checkpoint, step, val loss and parameter count",
        "Persistent disclaimer: proof of concept only; verify everything",
    ], size=14, space_after=8)
    add_rect(slide, 6.5, 5.12, 6.28, 0.78, NAVY, rounded=True, radius=0.1)
    add_text(slide, 6.72, 5.27, 5.9, 0.5, ".venv\\Scripts\\python.exe app.py --port 7860", size=15, color=WHITE, bold=True, font="Consolas", anchor=MSO_ANCHOR.MIDDLE)
    add_text(slide, 6.5, 6.08, 6.28, 0.7, "Runs locally on GPU or CPU. Raw data and checkpoints are absent from Git; the public Hugging Face demo was intentionally deferred until a clean corpus is used.", size=11.5, color=MUTED, italic=True)
    set_notes(
        slide,
        "The demo is a local Gradio app. It is intentionally simple: choose a model, type a question or pick an example, adjust decoding, and generate. "
        "Everything runs on a local GPU. We did not publish it publicly because the training corpus contains SAP-derived text and contact data, and the dataset provenance is unresolved. "
        "A local demo is enough to prove the point.",
    )

    # ------------------------------------------------------------------ 13 Limitations & lessons
    slide = base_slide(prs, "12 · Reflection", "Limitations and lessons learned", 13)
    add_card(slide, 0.55, 1.55, 5.95, 5.0, "Limitations", [
        "Mixed, noisy corpus; only ~230 kept rows from the actual HANA troubleshooting guide",
        "2.1M training tokens and 5–8M parameters limit fluency and generalisation",
        "Overfitting: train loss ~1.6–2.0 vs validation ~3.0",
        "No retrieval, SAP Note lookup or fact verification; single-turn 1,024-token context",
        "Dataset provenance and PII concerns → no raw data, weights or public demo release",
        "Perplexity on held-out sections is not a measure of SAP expertise",
    ], accent=RED, body_size=14, title_size=19)
    add_card(slide, 6.78, 1.55, 6.0, 5.0, "Lessons learned", [
        "Data quality dominated everything else; more model tuning would not fix topic mixing",
        "A full from-scratch LLM pipeline is very feasible on an 8 GB GPU for small models",
        "BPE from scratch is fast (~5 s) and compact when implemented with pair counts + an inverted index",
        "Legal/PII review and strict train/validation/test isolation are part of ML engineering",
        "Benchmark and small-batch sanity tests before long runs; 1–3 h budget was far more than needed",
        "A clear scope and honest disclaimers make a small PoC credible",
    ], accent=TEAL, body_size=14, title_size=19)
    set_notes(
        slide,
        "The biggest technical lesson is that data quality dominated model size. A larger model trained on the same mixed corpus would still mix topics. "
        "The biggest positive lesson is feasibility: on an 8 GB GPU, training a small Transformer from scratch takes minutes and under 2 GB of VRAM. "
        "We also treated privacy and provenance as engineering requirements, not afterthoughts.",
    )

    # ------------------------------------------------------------------ 14 Engineering
    slide = base_slide(prs, "13 · Engineering", "Reproducibility: repo, tests and CI", 14)
    repo_lines = [
        "app.py                 local Gradio demo",
        "configs/               mini.yaml, base.yaml",
        "data/ · checkpoints/   local only (gitignored)",
        "reports/               metrics · plots · screenshots",
        "docs/                  architecture · cards · runbook",
        "slides/                outline · build_deck.py · PPTX",
        "scripts/               prepare_data · tokenizer · report",
        "src/basisllm/          tokenizer · model · train · demo",
        "tests/                 11 fast CPU tests",
        ".github/workflows/     ruff + pytest on CPU PyTorch",
    ]
    add_rect(slide, 0.55, 1.55, 6.55, 4.9, NAVY, rounded=True, radius=0.04)
    add_text(slide, 0.82, 1.72, 6.0, 0.3, "Repository layout", size=14, color=RGBColor(0x5E, 0xEA, 0xD4), bold=True)
    y = 2.18
    for line in repo_lines:
        add_text(slide, 0.82, y, 6.05, 0.3, line, size=11.5, color=WHITE, font="Consolas")
        y += 0.39
    add_text(slide, 0.55, 6.6, 6.55, 0.3, "Code: MIT · data/weights not redistributed · dataset not covered by MIT", size=10.5, color=MUTED, italic=True)
    add_card(slide, 7.35, 1.55, 5.43, 2.3, "Quality gates", [
        "11 pytest tests: BPE round-trip, causality, KV-cache parity, packed masks, splits, prompts",
        "ruff clean; GitHub Actions runs CPU tests without dataset or GPU",
        "scripts/check_env.py verifies CUDA + bf16 before training",
    ], accent=BLUE, body_size=12.5, title_size=16)
    add_card(slide, 7.35, 4.05, 5.43, 2.4, "Committed evidence", [
        "reports/summary.json + training/eval JSONs · 3 figures + 2 demo screenshots",
        "docs: data card, model card, evaluation, architecture, setup, runbook, process log",
        "slides/SAP_Basis_Mini_GPT_PoC.pptx built by slides/build_deck.py",
    ], accent=TEAL, body_size=12.5, title_size=16)
    add_text(slide, 7.35, 6.55, 5.45, 0.3, REPO_URL, size=10.5, color=BLUE, italic=True)
    set_notes(
        slide,
        "The repository is deliberately organised so someone can reproduce the proof of concept: data preparation, tokenizer, training, evaluation and demo are separate commands. "
        "Raw data and checkpoints are gitignored. Tests use synthetic toy data and run on CPU, so CI is fast and does not need the dataset or a GPU. "
        "Reports, plots, docs and the deck are generated from actual run outputs.",
    )

    # ------------------------------------------------------------------ 15 Next steps
    slide = base_slide(prs, "14 · Wrap-up", "From proof of concept to something useful", 15)
    steps = [
        ("1", "Own the data", "Replace the mixed corpus with a clean, licensed set of SAP Basis troubleshooting sections; keep PII out by design."),
        ("2", "Add retrieval", "Pair the tiny model with curated knowledge cards and citations so facts come from vetted sources, not weights."),
        ("3", "Scale carefully", "Increase model/data size only after corpus quality is fixed; re-run group-aware held-out evaluation."),
        ("4", "Evaluate like a product", "Domain rubric, adversarial prompts, failure taxonomy and human review before any public or operational use."),
    ]
    y = 1.6
    for num, title, body in steps:
        add_rect(slide, 0.55, y, 0.62, 0.86, TEAL if num in {"1", "3"} else BLUE, rounded=True, radius=0.15)
        add_text(slide, 0.55, y + 0.17, 0.62, 0.5, num, size=24, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, 1.38, y + 0.02, 6.9, 0.35, title, size=17, color=NAVY, bold=True)
        add_text(slide, 1.38, y + 0.4, 6.95, 0.5, body, size=12.5, color=TEXT)
        y += 1.05
    add_rect(slide, 8.65, 1.6, 4.13, 4.05, NAVY, rounded=True, radius=0.06)
    add_text(slide, 8.95, 1.85, 3.55, 0.5, "Bottom line", size=20, color=AMBER, bold=True)
    add_text(slide, 8.95, 2.45, 3.55, 2.1, "A small LLM — tokenizer, Transformer, training loop, sampler and demo — can be built from scratch on a single GPU in an afternoon.", size=15, color=WHITE, bold=True)
    add_text(slide, 8.95, 4.5, 3.55, 0.9, "The bottleneck is not compute. It is clean, well-scoped, lawfully usable data.", size=13.5, color=RGBColor(0xCB, 0xD5, 0xE1))
    add_rect(slide, 0.55, 6.05, 12.23, 0.8, TEAL_LIGHT, rounded=True, radius=0.1)
    add_text(slide, 0.85, 6.2, 11.6, 0.5, "Thank you  ·  Questions?  ·  Docs: README · docs/ · slides/  ·  Local demo: python app.py", size=15, color=TEAL, bold=True, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
    set_notes(
        slide,
        "To turn this proof of concept into something genuinely useful, the first step is a clean, well-scoped, lawfully usable SAP Basis corpus. "
        "Then add retrieval with citations, scale the model only after data quality is fixed, and evaluate against a real domain rubric. "
        "The bottom line: one GPU is more than capable of training a small LLM from scratch; the hard part is the data.",
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"[deck] saved {OUT} with {len(prs.slides)} slides")


if __name__ == "__main__":
    build()
