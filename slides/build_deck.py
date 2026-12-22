"""Build the BasisMini v2 process deck from live reports, figures and screenshots.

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
TOTAL = 19


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def add_text(slide, x, y, w, h, text, size=16, color=TEXT, bold=False, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, font=FONT, italic=False):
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
    run.text = str(text)
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return box


def add_bullets(slide, x, y, w, h, items, size=16, color=TEXT, accent=TEAL, space_after=7, line_spacing=1.02):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    first = True
    for item in items:
        level, text = item if isinstance(item, tuple) else (0, item)
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        prefix = "" if level == 0 else "      "
        rb = p.add_run()
        rb.text = prefix + ("•  " if level == 0 else "–  ")
        rb.font.name = FONT
        rb.font.size = Pt(size if level == 0 else size - 1.5)
        rb.font.bold = True
        rb.font.color.rgb = accent if level == 0 else MUTED
        rt = p.add_run()
        rt.text = str(text)
        rt.font.name = FONT
        rt.font.size = Pt(size if level == 0 else size - 1.5)
        rt.font.color.rgb = color if level == 0 else MUTED
    return box


def add_rect(slide, x, y, w, h, fill, line=None, rounded=False, radius=0.08):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                                   Inches(x), Inches(y), Inches(w), Inches(h))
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


def add_card(slide, x, y, w, h, title, lines, accent=TEAL, title_size=17, body_size=13,
             fill=WHITE, title_color=TEXT, bullet=True):
    add_rect(slide, x, y, w, h, fill, BORDER, rounded=True, radius=0.06)
    add_rect(slide, x, y, 0.08, h, accent)
    if title:
        add_text(slide, x + 0.24, y + 0.14, w - 0.42, 0.36, title, size=title_size, color=title_color, bold=True)
    if lines:
        if bullet:
            add_bullets(slide, x + 0.24, y + (0.64 if title else 0.18), w - 0.42, h - (0.78 if title else 0.3),
                        lines, size=body_size, accent=accent, space_after=5)
        else:
            add_text(slide, x + 0.24, y + (0.64 if title else 0.18), w - 0.42, h - (0.78 if title else 0.3),
                     "\n".join(str(i) for i in lines), size=body_size, color=TEXT)


def add_table(slide, x, y, w, h, data, col_widths=None, font_size=12, header_size=12, row_height=0.37, align_center=True):
    rows, cols = len(data), len(data[0])
    table = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(h)).table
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
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r == 0 else (WHITE if r % 2 == 1 else ROW_ALT)
    return table


def add_stat_tile(slide, x, y, w, h, value, label, accent=TEAL, value_size=28, label_size=11.5):
    add_rect(slide, x, y, w, h, WHITE, BORDER, rounded=True, radius=0.08)
    add_rect(slide, x, y, w, 0.07, accent)
    add_text(slide, x + 0.15, y + 0.18, w - 0.3, 0.5, str(value), size=value_size, color=accent, bold=True)
    add_text(slide, x + 0.15, y + h - 0.5, w - 0.3, 0.4, label, size=label_size, color=MUTED)


def add_image_fit(slide, image_path: Path, x, y, w, h, border=False):
    with Image.open(image_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    box_aspect = w / h
    if aspect >= box_aspect:
        width, height = w, w / aspect
    else:
        width, height = h * aspect, h
    left, top = x + (w - width) / 2, y + (h - height) / 2
    if border:
        add_rect(slide, left - 0.05, top - 0.05, width + 0.1, height + 0.1, WHITE, BORDER)
    return slide.shapes.add_picture(str(image_path), Inches(left), Inches(top), Inches(width), Inches(height))


def set_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def base_slide(prs, kicker, title, page):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = BG
    add_rect(slide, 0, 0, SLIDE_W, 0.09, TEAL)
    add_text(slide, 0.55, 0.28, 11.8, 0.28, kicker.upper(), size=11.5, color=TEAL, bold=True)
    add_text(slide, 0.55, 0.57, 12.25, 0.62, title, size=25, color=NAVY, bold=True)
    add_text(slide, 0.55, 7.12, 9.5, 0.25, "BasisMini v2  ·  Retrieval-grounded SAP Basis helper + from-scratch tiny LLM PoC  ·  2026", size=9, color=MUTED)
    add_text(slide, 12.15, 7.12, 0.65, 0.25, f"{page:02d}/{TOTAL}", size=9.5, color=MUTED, align=PP_ALIGN.RIGHT)
    return slide


def build() -> None:
    summary = load_json(REPORTS / "summary.json")
    retrieval = load_json(REPORTS / "retrieval_eval.json")
    data = load_json(REPORTS / "data_stats.json")
    manifest = load_json(ROOT / "knowledge" / "synthetic" / "manifest.json")
    mini, base = summary["training"]["mini"], summary["training"]["base"]
    ev_mini, ev_base = summary["evaluation"]["mini"]["splits"], summary["evaluation"]["base"]["splits"]
    syn_mini = summary["synthetic_unseen_card_evaluation"]["mini"]["splits"]["test"]
    syn_base = summary["synthetic_unseen_card_evaluation"]["base"]["splits"]["test"]
    v1_mini, v1_base = summary["v1_evaluation"]["mini"], summary["v1_evaluation"]["base"]
    rm = retrieval["metrics"]

    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)

    # 1 ---------------------------------------------------------------- Title
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = NAVY
    add_rect(slide, 0, 0, 0.18, SLIDE_H, TEAL)
    add_rect(slide, 9.35, 0, 3.98, SLIDE_H, NAVY_SOFT)
    add_rect(slide, 9.35, 0, 0.08, SLIDE_H, AMBER)
    add_text(slide, 0.8, 0.85, 8.2, 0.35, "PROOF OF CONCEPT  ·  v2  ·  DECEMBER 2026", size=13, color=RGBColor(0x5E, 0xEA, 0xD4), bold=True)
    add_text(slide, 0.72, 1.35, 8.6, 1.15, "BasisMini", size=64, color=WHITE, bold=True)
    add_text(slide, 0.8, 2.6, 8.4, 1.15, "From building a tiny LLM from scratch to trustworthy, cited SAP Basis answers", size=25, color=WHITE)
    add_rect(slide, 0.82, 4.05, 1.6, 0.07, AMBER)
    add_text(slide, 0.8, 4.3, 8.15, 1.4,
             "v1 proved a full from-scratch LLM stack runs on a single GPU — but its free-form answers were wrong. "
             "v2 combines a cited, retrieval-grounded Basis helper (primary) with a retrained, clearly separated tiny-LLM panel (experimental).",
             size=15, color=RGBColor(0xCB, 0xD5, 0xE1))
    add_text(slide, 0.8, 6.55, 8.3, 0.35, "github.com/Shally1986/sap-basis-mini-gpt", size=10.5, color=RGBColor(0x94, 0xA3, 0xB8))
    facts = [
        ("100%", "retrieval top-1 & grounded-answer accuracy (52 in-house cases)"),
        ("6 / 6", "out-of-scope questions refused (no guess)"),
        ("2,000", "synthetic Q&A pairs from 26 curated cards"),
        ("100%", "tokenizer text used: 10.6M characters, no cap"),
        ("2.6–3.2 min", "tiny-LLM training time per model on 8 GB NVIDIA GPU"),
    ]
    y = 0.95
    for value, label in facts:
        add_text(slide, 9.8, y, 3.05, 0.5, value, size=27, color=AMBER, bold=True)
        add_text(slide, 9.8, y + 0.48, 3.05, 0.5, label, size=10.5, color=RGBColor(0xCB, 0xD5, 0xE1))
        y += 1.18
    set_notes(slide, "This is v2 of the BasisMini proof of concept. After testing v1, the user — a Basis expert — correctly found the tiny from-scratch model's free-form answers unreliable. v2 keeps that engineering PoC but makes a cited, retrieval-grounded helper the primary answer path, adds a curated Basis knowledge base and 2,000 synthetic Q&A pairs, and retrains both tiny models on all kept real rows with a tokenizer trained on 100% of text.")

    # 2 ---------------------------------------------------------------- Goal & pivot
    slide = base_slide(prs, "01 · Goal & evolution", "From 'build an LLM from scratch' to 'answers a Basis expert can trust'", 2)
    add_card(slide, 0.55, 1.5, 3.95, 4.95, "v1 — what we proved", [
        "Byte-level BPE, decoder-only GPT, training loop, sampler and Gradio demo built from scratch",
        "Two models trained locally: 5.34M and 7.87M parameters",
        "Loss fell from ~7.7 to ~3.0; held-out ppl ~18–21",
        "Weakness: free-form replies often wrong, repetitive or mixed SAP topics — user correctly rejected them",
    ], accent=MUTED, body_size=13.5)
    add_card(slide, 4.7, 1.5, 3.95, 4.95, "v2 — what we changed", [
        "Primary: retrieval-grounded helper over 26 original curated Basis cards + 3,577 local dataset sections",
        "Deterministic cited answers; strict 'No reliable match' fallback; no LLM facts in main answer",
        "Full-data retrain: no 12k cap, tokenizer on 100% of 10.6M chars",
        "2,000 synthetic Q&A pairs from cards (procedural + zero-cost OpenCode Go models)",
        "Tiny LLM kept in a separate, unverified experimental panel",
    ], accent=TEAL, body_size=13)
    add_card(slide, 8.85, 1.5, 3.93, 4.95, "Why not rename to HANA?", [
        "The dataset is NOT HANA-only",
        "It mixes HANA troubleshooting with SAP BTP/Cloud, S/4HANA security, ABAP and other guides",
        "Only a minority of sections are actual HANA troubleshooting",
        "So 'Basis' stays — and curated cards drive correctness rather than pretending the corpus is HANA-only",
    ], accent=AMBER, body_size=13)
    add_rect(slide, 0.55, 6.65, 12.23, 0.38, NAVY, rounded=True, radius=0.12)
    add_text(slide, 0.8, 6.72, 11.8, 0.28, "User decisions: Layout A · 2,000 synthetic pairs · agent + OpenCode zero-cost models · confirmed Beam Contributor is $0/1M", size=11, color=WHITE, bold=True)
    set_notes(slide, "The project evolved in two clear stages. v1 proved the full from-scratch pipeline but failed the real test: useful answers for a Basis expert. v2 responds with a combined architecture: retrieval grounding for correctness, plus a full-data and synthetic-Q&A retrain of the tiny LLM as an experimental artifact. We also clarified why the name stays BasisMini: the dataset is a mix of SAP content, not HANA-only.")

    # 3 ---------------------------------------------------------------- Environment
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
    add_table(slide, 0.55, 1.55, 6.55, 4.5, env_rows, col_widths=[1.6, 4.0], font_size=12.5, row_height=0.46)
    add_card(slide, 7.4, 1.55, 5.38, 2.3, "Everything project-local", [
        "Everything runs from the repository folder",
        "Python, uv caches, data, checkpoints, runs inside workspace; .venv/.python/.cache/data/checkpoints/runs gitignored",
        "Only GitHub CLI was system-level (winget); OpenCode desktop CLI used for synthetic generation",
    ], accent=TEAL, body_size=12.5)
    add_card(slide, 7.4, 4.05, 5.38, 2.0, "Verified", [
        "CUDA available · bf16 matmul OK · 8 GB VRAM",
        "17 CPU tests + ruff in GitHub Actions CI",
        "Two v1 CI runs + v2 CI run all passed",
    ], accent=BLUE, body_size=12.5)
    add_text(slide, 0.55, 6.3, 12.2, 0.55, "No CUDA toolkit, WSL or Docker needed — PyTorch wheels bundle CUDA 13.2. Raw dataset and dataset-derived checkpoints never leave the local environment.", size=11.5, color=MUTED, italic=True)
    set_notes(slide, "The environment is unchanged from v1: a single 8 GB NVIDIA GPU. Everything project-specific lives under the workspace. For v2 we additionally used the locally installed OpenCode CLI to call zero-cost OpenCode Go models for synthetic paraphrases. No paid API key was used.")

    # 4 ---------------------------------------------------------------- Dataset audit
    slide = base_slide(prs, "03 · Data audit", "The dataset: useful, but a mixed SAP corpus with PII", 4)
    add_stat_tile(slide, 0.55, 1.5, 2.55, 1.25, f"{data['source_rows']:,}", "source parquet rows", accent=TEAL, value_size=29)
    add_stat_tile(slide, 3.24, 1.5, 2.55, 1.25, "2 cols", "header · content", accent=BLUE, value_size=25)
    add_stat_tile(slide, 5.93, 1.5, 2.55, 1.25, "108", "PII/contact rows dropped", accent=RED, value_size=29)
    add_bullets(slide, 0.55, 3.05, 7.9, 3.1, [
        "orkungedik/SAP-basis-dataset @ e296c1d8 — tagged apache-2.0 by uploader; underlying text provenance unverified",
        "Mixed SAP material: HANA troubleshooting/performance + SAP BTP/Cloud, S/4HANA security, ABAP and other guides",
        "Section numbers restart across documents; same prefix can mean unrelated content",
        "Parquet contains real contact-list rows (names, emails, phones) → regex PII scan drops rows before writing training data",
        "trans.csv (~12.5k lines of tcodes + real contact details) was deliberately never downloaded",
        "HANA-only rename would be misleading — only a minority of sections are HANA troubleshooting",
    ], size=13.5, space_after=7)
    add_card(slide, 8.75, 1.5, 4.03, 4.95, "Guardrails", [
        "Raw parquet, processed JSONL and dataset-derived checkpoints are local and gitignored",
        "Repository holds code, original curated cards, synthetic Q&A generated only from those cards, docs and reports",
        "No SAP documentation text copied into the KB; no SAP Note numbers allowed",
        "Dataset-derived model is never publicly hosted",
        "SAP and SAP Basis are trademarks of SAP SE; not affiliated",
    ], accent=RED, body_size=12.5)
    set_notes(slide, "The Hugging Face dataset remains a mixed and legally murky source. v2 keeps it strictly local. It contains contact rows that our scan drops, and we never touch trans.csv. Importantly, because it is not a clean SAP Basis or HANA corpus, we do not pretend a larger tiny model trained on it can answer Basis questions reliably. Curated cards and synthetic data derived from them are the clean, public-safe source for the grounded helper.")

    # 5 ---------------------------------------------------------------- Data v2 cleaning
    slide = base_slide(prs, "04 · Data v2", "Full-data cleaning: no length cap, 3,577 sections kept", 5)
    funnel = [
        ["Stage", "Rows"],
        ["Source parquet", f"{data['source_rows']:,}"],
        ["Drop short (<80 chars)", f"− {data['dropped_short']}"],
        ["Drop PII / contact rows", f"− {data['dropped_pii']}"],
        ["Drop exact duplicates", f"− {data['dropped_duplicate']}"],
        ["Kept (all lengths)", f"{data['rows_after_cleaning']:,}"],
    ]
    add_table(slide, 0.55, 1.55, 4.25, 2.8, funnel, col_widths=[2.8, 1.0], font_size=12.5, row_height=0.4)
    add_bullets(slide, 0.55, 4.6, 4.3, 2.0, [
        ("Splits by whole section groups: 2,861 / 358 / 358 (80/10/10)"),
        ("121 rows > 12,000 chars now included; 32 > 24,000; max 264,923"),
        ("Total response text 11.62M chars; tokenizer trained on 100% of 10.6M training chars (10.0 s)"),
    ], size=12.5, space_after=5)
    add_image_fit(slide, FIGURES / "data_overview.png", 5.05, 1.45, 7.8, 4.85, border=True)
    add_text(slide, 5.2, 6.42, 7.6, 0.35, "Largest section groups and final split (data_overview.png). PII handling unchanged from v1.", size=10.5, color=MUTED)
    set_notes(slide, "Per the user's request, the v2 cleaning removes the 12,000-character cap. That takes kept rows from 3,456 to 3,577. Splits are 2,861 train, 358 validation and 358 test by whole section groups. The tokenizer is trained from scratch on 100% of the 10.6 million training characters, no cap, in 10 seconds. Long reference tables are now part of the data; packing handles them, but they make real-held-out perplexity harder and less comparable to v1.")

    # 6 ---------------------------------------------------------------- Curated KB
    slide = base_slide(prs, "05 · Curated knowledge base", "26 original Basis cards: the source of trustworthy answers", 6)
    cats = [
        ("Availability & startup", "system down, work-process restart, DB connect, system hang"),
        ("Performance & workload", "backlog, CPU, ABAP memory, locks, DB time"),
        ("Diagnostics & logs", "ST22 dumps, SM13 updates, support evidence"),
        ("Jobs, spool, transports", "SM37 cancelled/stuck, SP01/SPAD, STMS import & release/export"),
        ("Interfaces & RFC", "SM59, SM58/SMQ1/SMQ2, IDoc WE02/BD87/WE20"),
        ("Users, security, HANA", "SU53/auth, logon/SSO, TLS, HANA memory/SQL/HSR"),
    ]
    y = 1.55
    for name, desc in cats:
        add_rect(slide, 0.55, y, 7.35, 0.68, WHITE, BORDER, rounded=True, radius=0.08)
        add_text(slide, 0.75, y + 0.11, 2.5, 0.45, name, size=12.5, color=TEAL, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        add_text(slide, 3.25, y + 0.11, 4.45, 0.45, desc, size=11.5, color=TEXT, anchor=MSO_ANCHOR.MIDDLE)
        y += 0.77
    add_card(slide, 8.2, 1.55, 4.58, 4.6, "Every card contains", [
        "Summary, likely causes, ordered checks, next steps",
        "Cautions and escalation criteria",
        "Tcodes, keywords, example questions",
        "Original wording — no SAP docs copied, no SAP Note numbers (enforced by tests)",
        "Eval set: 52 curated questions (2/card) + 6 out-of-scope",
    ], accent=BLUE, body_size=12.5)
    add_text(slide, 0.55, 6.3, 12.2, 0.55, "Example [KB-13] Background job cancelled in SM37: check job log/spool → ST22/SM21 → variant/user/file/RFC/DB checks → fix cause → rerun carefully. Caution: don't rerun mass updates blindly; don't grant SAP_ALL.", size=11.5, color=MUTED, italic=True)
    set_notes(slide, "The curated knowledge base is the foundation of correctness. We wrote 26 original cards spanning the most common Basis troubleshooting areas, each with structured checks, next steps, cautions and escalation criteria. Tests reject any SAP Note number and verify schema. No SAP documentation text was copied. It is generic guidance, not a replacement for official docs, but it gives us a clean, MIT-licensed source for grounded answers and synthetic data.")

    # 7 ---------------------------------------------------------------- Retrieval architecture
    slide = base_slide(prs, "06 · Grounded architecture", "How a grounded answer is built — no LLM facts", 7)
    flow = [
        ("1", "User question", "tokens: lowercase words + tcodes, stop-words removed", TEAL_LIGHT),
        ("2", "BM25 retrieval (2 indexes)", "26 curated cards (title/keywords/tcodes/examples weighted) · 3,577 local dataset sections", BLUE_LIGHT),
        ("3", "Confidence rules", "curated: High ≥10 / Med ≥4 + coverage gates · dataset: score ≥7, coverage ≥0.67, ≥2 terms", AMBER_LIGHT),
        ("4", "Deterministic composer", "card → structured cited answer [KB-xx] (+ strong excerpts [DS:row_xxxxx]) · dataset-only → extractive snippet · else NO MATCH", TEAL_LIGHT),
        ("5", "Sources + fallback", "scores, coverage, top checks/snippets shown · 'No reliable match' instead of guessing", BLUE_LIGHT),
    ]
    y = 1.5
    for num, title, desc, fill in flow:
        add_rect(slide, 0.55, y, 0.62, 0.78, TEAL if num in {"1", "3", "5"} else BLUE, rounded=True, radius=0.15)
        add_text(slide, 0.55, y + 0.16, 0.62, 0.45, num, size=22, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
        add_rect(slide, 1.35, y, 7.25, 0.78, fill, BORDER, rounded=True, radius=0.08)
        add_text(slide, 1.55, y + 0.07, 6.9, 0.28, title, size=14, color=NAVY, bold=True)
        add_text(slide, 1.55, y + 0.36, 6.9, 0.36, desc, size=10.8, color=TEXT)
        y += 0.93
    add_card(slide, 8.95, 1.5, 3.83, 2.6, "Why this is trustworthy", [
        "Answers come from vetted cards/extracts, not model weights",
        "Every answer cites its source(s)",
        "No match → refusal, not hallucination",
        "Dataset excerpts only when clearly on-topic",
    ], accent=TEAL, body_size=12)
    add_card(slide, 8.95, 4.28, 3.83, 2.35, "Tiny LLM panel — separate", [
        "Runs only when user opens accordion and clicks",
        "Labelled experimental / unverified",
        "Never edits or feeds the grounded answer",
        "Layout A chosen by the user",
    ], accent=AMBER, body_size=12, title_size=15)
    add_text(slide, 0.55, 6.3, 8.1, 0.45, "Layout A: verified answer first; experimental tiny-LLM note below in its own box.", size=11.5, color=MUTED, italic=True)
    set_notes(slide, "This is the heart of v2. The user's question is tokenized and searched against two separate BM25 indexes. Curated cards are preferred when they pass confidence thresholds; the structured answer is rendered deterministically with a citation. Strongly relevant dataset excerpts can be appended, otherwise a dataset-only match returns a clearly labelled extractive excerpt. If nothing passes, the helper says it found no reliable match rather than guessing. The from-scratch tiny LLM lives in a separate accordion and never contributes to this path.")

    # 8 ---------------------------------------------------------------- Retrieval eval
    slide = base_slide(prs, "07 · Retrieval evaluation", "Retrieval evaluation: 58/58 correct on the in-house suite", 8)
    add_stat_tile(slide, 0.55, 1.5, 2.38, 1.28, f"{rm['curated_top1_accuracy']*100:.0f}%", "curated Top-1 (52 cases)", accent=TEAL, value_size=29)
    add_stat_tile(slide, 3.07, 1.5, 2.38, 1.28, f"{rm['curated_mrr']:.3f}", "MRR (52 cases)", accent=BLUE, value_size=29)
    add_stat_tile(slide, 5.59, 1.5, 2.38, 1.28, f"{rm['grounded_answer_accuracy']*100:.0f}%", "grounded-answer accuracy", accent=TEAL, value_size=29)
    add_stat_tile(slide, 8.11, 1.5, 2.38, 1.28, f"{rm['out_of_scope_no_match_rate']*100:.0f}%", "OOS refused (6/6)", accent=AMBER, value_size=29)
    add_stat_tile(slide, 10.63, 1.5, 2.15, 1.28, "15 ms", "mean answer time", accent=BLUE, value_size=26)
    add_card(slide, 0.55, 3.08, 5.9, 3.55, "What was tested", [
        "52 curated-card questions (two independent phrasings per card) + 6 off-topic questions",
        "Index: 26 cards + 3,577 local dataset sections; build 2.3 s",
        "Grounded answer must cite the expected card; OOS must return no grounded answer and no sources",
        "Dataset-only excerpt path checked separately (partial-coverage warning, no generated steps)",
        "In-house regression suite: 5 ambiguous/failing cases were fixed with realistic examples, stop-words, and stricter dataset-only coverage (≥0.67, ≥2 matched terms)",
    ], accent=TEAL, body_size=12.5)
    add_card(slide, 6.65, 3.08, 6.13, 3.55, "Example answer structure ([KB-13] Job cancelled)", [
        "Category · Confidence: High · Grounding [KB-13]",
        "Summary → Likely causes (5) → Checks to run (5, with SM37/ST22/SM21/SM12)",
        "Next steps (3) → Cautions (no blind rerun; no SAP_ALL shortcut)",
        "Escalate if → Related transactions → Sources [KB-13]",
        "Supplementary dataset excerpts only when clearly on-topic (e.g. HANA CPU → row_00047)",
    ], accent=BLUE, body_size=12.5)
    set_notes(slide, "On the in-house evaluation suite, every one of the 52 curated questions gets the expected card as its primary citation, and all six out-of-scope questions are refused. Mean answer time is about 15 milliseconds. We are transparent that this is an in-house suite built alongside the KB, and that five initially failing or ambiguous cases were fixed by adding realistic phrasing examples and tightening dataset-only rules. It is a strong regression result, not an independent benchmark.")

    # 9 ---------------------------------------------------------------- Synthetic data
    slide = base_slide(prs, "08 · Synthetic Q&A", "2,000 synthetic Q&A pairs from the 26 curated cards", 9)
    add_stat_tile(slide, 0.55, 1.5, 2.38, 1.28, f"{manifest['total_generated']:,}", "total pairs", accent=TEAL, value_size=30)
    add_stat_tile(slide, 3.07, 1.5, 2.38, 1.28, f"{manifest['train_pairs']:,}", "train pairs (22 cards)", accent=BLUE, value_size=28)
    add_stat_tile(slide, 5.59, 1.5, 2.38, 1.28, f"{manifest['test_unseen_cards_pairs']}", "unseen-card test pairs (4 cards)", accent=AMBER, value_size=28)
    add_stat_tile(slide, 8.11, 1.5, 2.38, 1.28, f"{manifest['generator_counts']['procedural']:,}", "procedural pairs", accent=MUTED, value_size=28)
    add_stat_tile(slide, 10.63, 1.5, 2.15, 1.28, f"{manifest['generator_counts']['opencode_free_model']}", "external pairs", accent=TEAL, value_size=28)
    add_card(slide, 0.55, 3.05, 6.15, 3.6, "Generation: procedural + zero-cost OpenCode Go", [
        "Procedural: title/cause/tcode/category templates + prefixed examples + 4 deterministic answer styles",
        "External: local opencode-cli calls to subq-savant-1.4-free (336), beam-contributor (329), iceman-contributor-free (323)",
        "All three verified $0/1M input/output/cache; user asked to confirm beam-contributor → docs + API both confirm free (limited time/region)",
        "Free-tier incident: generic opencode/*-free endpoint hit workspace limit (HTTP 429, ~70 min retry); switched cleanly to OpenCode Go zero-cost models",
        "130 calls, 6 workers, ~19 min; raw cache local/gitignored",
    ], accent=TEAL, body_size=11.8)
    add_card(slide, 6.9, 3.05, 5.88, 3.6, "Validation & holdout isolation", [
        "Only card facts allowed; no new tcodes, no SAP Note numbers, no meta/refusals",
        "Checks: JSON parse, lengths, allowed tcodes, card overlap ≥0.22, ≥25 content tokens, unique questions",
        "15 external candidates rejected (10 off-topic, 2 meta, 3 duplicate); all quotas met",
        "4 holdout cards excluded from synthetic training: spool, transport import, HANA replication, authorization",
        "2,000 unique questions · 0 SAP Note mentions · MIT licence (derived only from MIT cards)",
    ], accent=BLUE, body_size=11.8)
    add_text(slide, 0.55, 6.75, 12.2, 0.3, "Files: knowledge/synthetic/train.jsonl (1,693) · test_unseen_cards.jsonl (307) · manifest.json · tests/test_synthetic.py", size=10.5, color=MUTED, italic=True)
    set_notes(slide, "We generated 2,000 question-answer pairs from the curated cards only, split evenly between deterministic procedural pairs and natural paraphrases from three zero-cost OpenCode Go models. The user asked us to confirm Beam Contributor is free: both the live model catalogue and OpenCode docs show $0 per million input, output and cache. Our first attempt used the generic free endpoint and hit its workspace limit; we discarded that incomplete run and regenerated cleanly with Go's zero-cost models. Strict validation rejected 15 external candidates, and four cards are held out entirely from synthetic training for an honest unseen-card LLM test.")

    # 10 --------------------------------------------------------------- LLM v2 setup
    slide = base_slide(prs, "09 · Tiny LLM v2", "Full-data + synthetic retrain of both from-scratch models", 10)
    add_card(slide, 0.55, 1.5, 5.95, 4.95, "What changed", [
        "No 12k character cap: 3,577 real sections (2,861 train / 358 val / 358 test)",
        "Tokenizer retrained from scratch on 100% of v2 training text: 10,601,005 chars, 10.0 s, vocab 2,048, 1,787 merges",
        "Training mix: 4,554 examples = 2,861 real train + 1,693 synthetic Q&A (857 procedural + 836 external)",
        "3,161,616 raw tokens → 3,088 packed 1,024-token blocks; 2,685,298 scored assistant tokens (84.9%)",
        "Validation/test remain real sections; 4-card synthetic holdout evaluated separately",
        "Architecture and hyperparameters otherwise same: mini 6×256, base 4×384, RoPE/RMSNorm/SwiGLU/SDPA, tied embeddings, AdamW, warmup+cosine, bf16, dropout 0.1",
    ], accent=TEAL, body_size=12.8)
    train_rows = [
        ["Setting", "mini v2", "base v2"],
        ["Peak LR / batch", "8e-4 / 16", "6e-4 / 12"],
        ["Steps planned / done", "1,930 / 1,620", "2,580 / 1,500"],
        ["Eval interval / patience", "60 / 4", "50 / 4"],
        ["Tokens seen", "26.54M", "18.43M"],
        ["Wall time", f"{mini['wall_time_sec']:.1f} s", f"{base['wall_time_sec']:.1f} s"],
        ["Avg throughput", "137.9k tok/s", "117.4k tok/s"],
        ["Peak VRAM", f"{mini['peak_vram_mb']:.0f} MB", f"{base['peak_vram_mb']:.0f} MB"],
    ]
    add_table(slide, 6.8, 1.5, 5.98, 4.25, train_rows, col_widths=[2.15, 1.55, 1.55], font_size=12.5, row_height=0.46)
    add_rect(slide, 6.8, 6.0, 5.98, 0.5, AMBER_LIGHT, rounded=True, radius=0.12)
    add_text(slide, 6.98, 6.09, 5.65, 0.34, "Both runs under 2 GB VRAM · 2.6–3.2 minutes on 8 GB NVIDIA GPU", size=12, color=TEXT, bold=True)
    set_notes(slide, "For v2, both tiny models were retrained on the larger data mix. No length cap, tokenizer on 100% of training text, and 1,693 synthetic Q&A pairs in training. Training is still transparent and small: mini used 1,620 of 1,930 planned steps before early stopping, base used 1,500 of 2,580. Both fit under 2 GB VRAM and finish in under three and a half minutes.")

    # 11 --------------------------------------------------------------- LLM v2 results
    slide = base_slide(prs, "10 · Tiny LLM v2 results", "Tiny LLM v2: real-section metrics and unseen-card Q&A", 11)
    add_stat_tile(slide, 0.55, 1.5, 2.95, 1.25, f"{ev_mini['test']['perplexity']:.2f}", "mini real test ppl (best)", accent=TEAL, value_size=29)
    add_stat_tile(slide, 3.67, 1.5, 2.95, 1.25, f"{ev_base['test']['perplexity']:.2f}", "base real test ppl", accent=BLUE, value_size=29)
    add_stat_tile(slide, 6.79, 1.5, 2.95, 1.25, f"{syn_base['perplexity']:.2f}", "base unseen-card syn ppl", accent=AMBER, value_size=29)
    add_stat_tile(slide, 9.91, 1.5, 2.87, 1.25, f"{syn_mini['perplexity']:.2f}", "mini unseen-card syn ppl", accent=RED, value_size=29)
    res_rows = [
        ["Metric", "mini v2", "base v2", "v1 reference (mini / base)"],
        ["Val loss / ppl", f"{ev_mini['val']['loss']:.4f} / {ev_mini['val']['perplexity']:.2f}", f"{ev_base['val']['loss']:.4f} / {ev_base['val']['perplexity']:.2f}", f"{v1_mini['val_loss']:.4f} / {v1_mini['val_ppl']:.2f} · {v1_base['val_loss']:.4f} / {v1_base['val_ppl']:.2f}"],
        ["Real test loss / ppl", f"{ev_mini['test']['loss']:.4f} / {ev_mini['test']['perplexity']:.2f}", f"{ev_base['test']['loss']:.4f} / {ev_base['test']['perplexity']:.2f}", f"{v1_mini['test_loss']:.4f} / {v1_mini['test_ppl']:.2f} · {v1_base['test_loss']:.4f} / {v1_base['test_ppl']:.2f}"],
        ["Synthetic unseen-card ppl", f"{syn_mini['perplexity']:.2f}", f"{syn_base['perplexity']:.2f}", "not evaluated in v1"],
    ]
    add_table(slide, 0.55, 3.08, 7.0, 2.25, res_rows, col_widths=[2.1, 1.45, 1.45, 2.4], font_size=11, row_height=0.52)
    add_text(slide, 7.75, 3.1, 5.03, 2.45,
             "Read carefully: v2 val/test are new and larger (2,861/358/358, giant tables included) plus synthetic Q&A in training — "
             "v1 vs v2 perplexity is not apples-to-apples. Mini v2 leads on real sections; base v2 leads on unseen-card synthetic Q&A (40.72 vs 44.00) — "
             "but both still pick wrong card topics on unseen cards. That is why the tiny LLM is experimental and retrieval is primary.",
             size=12.2, color=TEXT)
    add_rect(slide, 0.55, 5.75, 12.23, 0.85, AMBER_LIGHT, rounded=True, radius=0.08)
    add_text(slide, 0.82, 5.86, 11.7, 0.65,
             "Key interpretation: the tiny LLM remains a research artifact. Real held-out test ppl 20.18 (mini) / 20.51 (base) and unseen-card synthetic Q&A ppl 44.00 / 40.72 do not approach the reliability of cited retrieval.",
             size=12.5, color=TEXT, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    set_notes(slide, "Tiny LLM v2 results need careful framing. On the new harder real test split, mini is best at 20.18 perplexity, ahead of base at 20.51. On synthetic Q&A from four cards never seen in synthetic training, base is slightly better at 40.72 versus mini 44.00, but both make errors and frequently answer with the wrong card topic. v1 numbers came from a smaller, capped split and are shown only for reference. These results reinforce the design: the tiny LLM is a transparent engineering PoC, not the source of answers.")

    # 12 --------------------------------------------------------------- Results overview
    slide = base_slide(prs, "11 · Results overview", "Combined view: retrieval grounding vs from-scratch tiny LLM", 12)
    add_image_fit(slide, FIGURES / "results_overview.png", 0.55, 1.42, 12.23, 4.75, border=True)
    add_rect(slide, 0.55, 6.28, 3.95, 0.75, TEAL_LIGHT, rounded=True, radius=0.12)
    add_text(slide, 0.8, 6.36, 3.55, 0.58, "Retrieval: 100% top-1, answer accuracy and OOS refusal (58 in-house cases)", size=11.2, color=TEXT, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    add_rect(slide, 4.69, 6.28, 3.95, 0.75, BLUE_LIGHT, rounded=True, radius=0.12)
    add_text(slide, 4.94, 6.36, 3.55, 0.58, "Real test ppl: mini 20.18 · base 20.51 — new larger split; v1 not comparable", size=11.2, color=TEXT, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    add_rect(slide, 8.83, 6.28, 3.95, 0.75, AMBER_LIGHT, rounded=True, radius=0.12)
    add_text(slide, 9.08, 6.36, 3.55, 0.58, "Unseen-card synthetic Q&A ppl: base 40.72 · mini 44.00 — wrong-topic answers remain", size=11.2, color=TEXT, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    set_notes(slide, "This single chart summarizes the combined story. Panel 1 compares v1 and v2 on real held-out sections; v2 uses a larger, harder split and adds synthetic training, so the numbers are not directly comparable. Panel 2 shows v2 tiny models fail to generalize to synthetic Q&A from four unseen cards. Panel 3 shows the retrieval-grounded helper at 100 percent on the in-house 58-case suite. Correctness lives in the retrieval path.")

    # 13 --------------------------------------------------------------- Training curves
    slide = base_slide(prs, "12 · Training dynamics", "Learning curves v2: fast drop, then validation plateau", 13)
    add_image_fit(slide, FIGURES / "training_curves.png", 0.55, 1.45, 12.23, 4.65, border=True)
    add_card(slide, 0.55, 6.22, 3.95, 0.8, "", [], accent=TEAL)
    add_text(slide, 0.82, 6.33, 3.55, 0.58, "Loss falls from ~7.7 to ~3.1 within the first epochs; best mini step 1,380", size=11.3, color=TEXT, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    add_card(slide, 4.7, 6.22, 3.95, 0.8, "", [], accent=AMBER)
    add_text(slide, 4.97, 6.33, 3.55, 0.58, "Train loss reaches ~1.4–2.0 while validation flattens → overfitting persists", size=11.3, color=TEXT, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    add_card(slide, 8.85, 6.22, 3.93, 0.8, "", [], accent=BLUE)
    add_text(slide, 9.12, 6.33, 3.5, 0.58, "Early stopping: mini 1,620 steps · base 1,500 steps; best base step 1,300", size=11.3, color=TEXT, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    set_notes(slide, "The v2 curves show the same pattern as v1 but on a larger, less comparable validation set: rapid improvement then a plateau around 3.1 while training loss keeps falling. mini peaks at step 1,380 and early-stops at 1,620; base peaks at 1,300 and stops at 1,500. More data and synthetic Q&A helped format learning, but the models remain small and the real corpus is noisy.")

    # 14 --------------------------------------------------------------- Combined demo
    slide = base_slide(prs, "13 · Combined demo", "Layout A: cited grounded answer first, tiny LLM clearly separate", 14)
    add_image_fit(slide, FIGURES / "demo_screenshot.png", 0.55, 1.45, 5.45, 5.4, border=True)
    add_image_fit(slide, FIGURES / "demo_sources.png", 6.25, 1.45, 2.95, 5.4, border=True)
    add_text(slide, 9.45, 1.5, 3.33, 0.5, "What the user sees", size=17, color=NAVY, bold=True)
    add_bullets(slide, 9.45, 2.0, 3.33, 3.3, [
        "Question + example dropdown → Get grounded answer",
        "Answer card: KB-13 Background job cancelled in SM37 · High confidence · [KB-13]",
        "Checks: SM37 job/spool log, ST22/SM21, variant/user/file/RFC/DB, locks",
        "Status: deterministic, no LLM facts · 26 cards + 3,577 dataset sections",
        "Retrieved sources panel with scores, coverage, top checks",
        "Separate accordion for experimental mini/base v2 note",
    ], size=11.2, space_after=5)
    add_rect(slide, 9.45, 5.5, 3.33, 1.3, NAVY, rounded=True, radius=0.08)
    add_text(slide, 9.62, 5.6, 3.0, 0.3, "Run locally", size=12.5, color=AMBER, bold=True)
    add_text(slide, 9.62, 5.92, 3.0, 0.75, ".venv\\Scripts\\python.exe app.py --port 7860", size=12, color=WHITE, bold=True, font="Consolas")
    add_text(slide, 0.55, 6.9, 5.6, 0.25, "Verified in browser: example dropdown → KB-13 answer; tiny panel generated separately.", size=9.5, color=MUTED, italic=True)
    add_text(slide, 9.45, 6.86, 3.35, 0.3, "Public static Space (curated KB only): huggingface.co/spaces/shally1986/sap-basis-mini-gpt-demo", size=8.5, color=BLUE, italic=True)
    set_notes(slide, "This is layout A in the running local demo. The user asks a question, the primary answer is the cited KB-13 card with checks, next steps, cautions and sources. The sources panel shows scores and coverage. The from-scratch tiny LLM is in a separate accordion and is clearly marked unverified. We tested both paths in the browser; the tiny model generated separately and its output is never mixed into the grounded answer.")

    # 15 --------------------------------------------------------------- Qualitative comparison
    slide = base_slide(prs, "14 · Qualitative check", "Same question, two very different answer paths", 15)
    add_card(slide, 0.55, 1.5, 5.95, 4.95, "Grounded answer (primary) — [KB-13]", [
        "Deterministic, cited, actionable",
        "Likely causes: program/dump, variant/input, authorization, DB/lock/resource, output/spool",
        "First checks: SM37 job log + spool → ST22/SM21 → job definition → file/RFC/DB checks → other jobs/DB issues",
        "Next: fix cause; reschedule/release; verify partial data before rerun",
        "Cautions: no blind rerun of mass jobs; no SAP_ALL shortcut",
        "Outcome for the Basis expert: a structured checklist that can be checked against the system",
    ], accent=TEAL, body_size=13.2, title_size=16)
    add_card(slide, 6.75, 1.5, 6.03, 4.95, "Experimental tiny-LLM note (not used above)", [
        "For the same SM37 question, mini v2 generated a mostly structured answer, but it described the 'job stays scheduled' card — the wrong cause family",
        "On 4 unseen synthetic cards, answers frequently pick the wrong card topic (e.g. spool question → 'database connect' / 'work processes waiting')",
        "Synthetic unseen-card perplexity 44.00 (mini) / 40.72 (base)",
        "Still valuable: proves training pipeline, Q&A format learning, tokenizer/model code",
        "Never allowed to modify or replace the grounded answer",
    ], accent=AMBER, body_size=13, title_size=16)
    add_rect(slide, 0.55, 6.6, 12.23, 0.42, NAVY, rounded=True, radius=0.12)
    add_text(slide, 0.8, 6.67, 11.8, 0.3, "Design decision: correctness comes from retrieval + curated sources; the tiny LLM stays as an honest, visible engineering PoC.", size=12, color=WHITE, bold=True)
    set_notes(slide, "This slide makes the value of separation concrete. The grounded path gives the Basis expert a cited checklist from KB-13. The tiny LLM, given the same SM37 question, produced a structured answer about a different card — job stays scheduled instead of job cancelled. On unseen cards the mismatch is even clearer. Keeping the tiny LLM visible but separate preserves the from-scratch engineering achievement without letting it mislead users.")

    # 16 --------------------------------------------------------------- Why Option 1 vs Option 2 later
    slide = base_slide(prs, "15 · Roadmap choice", "Why retrieval + tiny LLM now, and what comes later", 16)
    add_card(slide, 0.55, 1.5, 6.0, 4.85, "Now — Option 1 (implemented + published)", [
        "Retrieval-grounded helper with curated KB + local dataset excerpts (local app)",
        "Deterministic cited answers, no guessing, sources panel",
        "Full-data + 2,000 synthetic Q&A retrain of both tiny LLMs (v2, local/experimental)",
        "Public-safe static HF Space (26 curated cards, runs in browser; no backend)",
        "Clean public 5.34M model trained ONLY on synthetic Q&A + chat_cli + F16 GGUF for llama.cpp (GitHub / v0.3.0)",
        "23 tests, CI, docs, 19-slide deck; MIT code/KB/synthetic data",
        "Honest limits: 26 cards, generic guidance, dataset provenance unresolved",
    ], accent=TEAL, body_size=12.2)
    add_card(slide, 6.8, 1.5, 5.98, 4.85, "Later — Option 2 (planned, not started)", [
        "Practical local assistant using a small pre-trained open model + RAG over a clean, licensed Basis corpus",
        "Keep the from-scratch v2 PoC as a separate track/artifact",
        "Best next improvements for current helper: expert-reviewed cards (more scenarios), richer retrieval evaluation with real Basis questions, curated knowledge ingestion with citations",
        "Guardrailed LLM rephrasing only with automatic extractive fallback",
        "Requires clean, lawful data and your expert review",
    ], accent=BLUE, body_size=13)
    add_rect(slide, 0.55, 6.55, 12.23, 0.45, AMBER_LIGHT, rounded=True, radius=0.12)
    add_text(slide, 0.8, 6.63, 11.8, 0.3, "The bottleneck is data, not compute: 8 GB NVIDIA GPU trains these tiny models in ~3 minutes; trustworthy coverage needs expert-curated knowledge.", size=11.5, color=TEXT, bold=True)
    set_notes(slide, "The user chose Option 1 now and deferred Option 2. Option 1 is fully implemented: grounded helper, full-data retrain, synthetic data, layout A. The clean synthetic-only model is published with both a Python chat harness and a llama.cpp-compatible F16 GGUF whose tokens and greedy outputs match PyTorch. Option 2 — a more capable pre-trained local model with RAG over a clean Basis corpus — stays on the roadmap. The most valuable immediate improvement is expanding and expert-reviewing the curated knowledge base, because 26 cards cannot cover the full Basis landscape.")

    # 17 --------------------------------------------------------------- Limitations
    slide = base_slide(prs, "16 · Limitations", "Limitations and lessons learned", 17)
    add_card(slide, 0.55, 1.5, 6.0, 4.95, "Limitations", [
        "Curated KB: 26 cards, original generic guidance — broad Basis coverage is limited",
        "52/52 retrieval result is an in-house suite tuned alongside the KB, not an external benchmark",
        "Local HF dataset is mixed/noisy with unresolved provenance; kept local only",
        "Tiny LLM v2: real test ppl ~20–23; unseen-card synthetic ppl ~41–44 and wrong-topic answers",
        "Synthetic data derived only from 26 cards teaches style/format, not new knowledge",
        "External synthetic generation relies on free/zero-cost model quotas (beam-contributor is time/region limited)",
        "No live SAP access, SAP Note verification, ticket context or multi-turn memory",
    ], accent=RED, body_size=12.5)
    add_card(slide, 6.78, 1.5, 6.0, 4.95, "Lessons learned", [
        "Data quality and task design dominated model size; v1's metric drop did not mean useful answers",
        "For trust, separate 'retrieve and cite' from 'generate': deterministic grounded composition beats a tiny LLM for facts",
        "Full-data + synthetic retrain is cheap on 8 GB NVIDIA GPU and still valuable as an engineering artifact",
        "Synthetic Q&A generation works well when strictly sourced from curated cards and validated",
        "Expert feedback (the user is a Basis expert) was the most valuable evaluation signal",
        "Always show sources, confidence and when you don't know",
    ], accent=TEAL, body_size=12.5)
    set_notes(slide, "The limitations are clear and documented. The curated KB is small and generic; retrieval evaluation is in-house. The local dataset remains noisy and legally unresolved. The tiny LLM still fails on unseen synthetic cards. The lessons are equally clear: separate trustworthy retrieval from generation, validate synthetic data strictly, and use domain-expert feedback as the primary quality signal.")

    # 18 --------------------------------------------------------------- Engineering
    slide = base_slide(prs, "17 · Engineering", "Reproducibility: repo, tests, CI and git history", 18)
    repo_lines = [
        "app.py                 Layout A demo: grounded + tiny LLM panel",
        "knowledge/             curated cards · eval set · synthetic Q&A",
        "models/clean_mini/     public 5.34M chat model + tokenizer + GGUF + card",
        "spaces/hf_space/       public-safe static Hugging Face Space",
        "reports/               metrics · figures · GGUF validation · v1 archive",
        "docs/                  architecture · cards · eval · deployment · log",
        "slides/                outline · build_deck.py · this PPTX",
        "scripts/               prep · synth · clean · GGUF · reports",
        "src/basisllm/          retrieval · model · chat_cli · train · generate",
        "tests/                 23 CPU tests (incl. GGUF + JS Space parity)",
        ".github/workflows/     ruff + pytest on CPU PyTorch (passing)",
    ]
    add_rect(slide, 0.55, 1.5, 6.7, 4.95, NAVY, rounded=True, radius=0.04)
    add_text(slide, 0.82, 1.65, 6.1, 0.3, "Repository layout", size=14, color=RGBColor(0x5E, 0xEA, 0xD4), bold=True)
    y = 2.08
    for line in repo_lines:
        add_text(slide, 0.82, y, 6.2, 0.3, line, size=11, color=WHITE, font="Consolas")
        y += 0.4
    add_card(slide, 7.5, 1.5, 5.28, 2.35, "Quality gates", [
        "23 pytest tests: BPE, causality/KV-cache, KB/no-note schema, retrieval, synthetic holdout, clean model, GGUF metadata/tensor parity/export, static Space + Node parity",
        "ruff clean (incl. spaces/hf_space); GitHub Actions CI on CPU PyTorch",
        "check_env verifies CUDA + bf16 before training",
    ], accent=BLUE, body_size=12, title_size=16)
    add_card(slide, 7.5, 4.05, 5.28, 2.4, "Committed evidence", [
        "metrics: summary, retrieval_eval, clean-model + GGUF-validation reports, training/eval JSONs",
        "4 charts + demo screenshots; v1 archive; 26-card KB + 2,000 synthetic Q&A",
        "public assets: models/clean_mini (best.pt + F16 GGUF, Release v0.3.0) + live static HF Space",
    ], accent=TEAL, body_size=12, title_size=16)
    add_text(slide, 7.5, 6.58, 5.3, 0.3, REPO_URL, size=10.5, color=BLUE, italic=True)
    set_notes(slide, "The repo keeps everything reproducible: curated KB and synthetic data are committed and MIT; raw data and checkpoints stay local. scripts generate data, train, evaluate and build reports. Tests cover the new retrieval and synthetic layers as well as the original tokenizer and model. CI passes on CPU, and v1 artifacts are preserved alongside v2 for comparison.")

    # 19 --------------------------------------------------------------- Wrap-up
    slide = base_slide(prs, "18 · Wrap-up", "What we delivered and what comes next", 19)
    steps = [
        ("1", "Use the grounded helper", "Ask Basis questions with tcodes/error text; read the cited checks and sources; report gaps as new KB card candidates."),
        ("2", "Review curated cards", "As a Basis expert, correct or extend the 26 cards and suggest new scenarios; expand the evaluation set with real questions."),
        ("3", "Grow synthetic data from approved cards", "Only after expert review, regenerate/expand Q&A with zero-cost OpenCode Go models; keep holdout cards isolated."),
        ("4", "Plan Option 2 later", "A pre-trained local model + RAG over a clean, licensed Basis corpus, with the from-scratch v2 PoC preserved separately."),
    ]
    y = 1.55
    for num, title, body in steps:
        add_rect(slide, 0.55, y, 0.62, 0.85, TEAL if num in {"1", "3"} else BLUE, rounded=True, radius=0.15)
        add_text(slide, 0.55, y + 0.17, 0.62, 0.5, num, size=24, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, 1.38, y + 0.02, 7.0, 0.35, title, size=17, color=NAVY, bold=True)
        add_text(slide, 1.38, y + 0.4, 7.0, 0.5, body, size=12, color=TEXT)
        y += 1.05
    add_rect(slide, 8.7, 1.55, 4.08, 4.05, NAVY, rounded=True, radius=0.06)
    add_text(slide, 9.0, 1.8, 3.5, 0.45, "Bottom line", size=20, color=AMBER, bold=True)
    add_text(slide, 9.0, 2.35, 3.5, 2.0,
             "A tiny LLM from scratch runs on a single GPU in minutes — but trustworthy Basis answers come from cited retrieval over curated knowledge, not from 5–8M parameters.",
             size=14, color=WHITE, bold=True)
    add_text(slide, 9.0, 4.15, 3.5, 1.4, "v2 local = 26 curated cards + 3,577 local sections + 2,000 synthetic Q&A + retrained mini/base + Layout A. Public = static cited Space + clean 5.34M chat model (models/clean_mini, chat_cli harness, F16 GGUF for llama.cpp).", size=10.5, color=RGBColor(0xCB, 0xD5, 0xE1))
    add_rect(slide, 0.55, 6.0, 12.23, 0.9, TEAL_LIGHT, rounded=True, radius=0.1)
    add_text(slide, 0.85, 6.07, 11.6, 0.38, "Thank you · Questions? · Docs: README · docs/ · slides/ · Demo: python app.py · Chat: chat_cli · GGUF: llama.cpp", size=12, color=TEAL, bold=True, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
    add_text(slide, 0.85, 6.44, 11.6, 0.34, "GitHub: github.com/Shally1986/sap-basis-mini-gpt · Space: huggingface.co/spaces/shally1986/sap-basis-mini-gpt-demo", size=10.5, color=TEAL, bold=True, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
    set_notes(slide, "To close: use the grounded helper and tell us where the knowledge base is missing or wrong. As a Basis expert, reviewing and extending cards is the highest-value next step. Synthetic data should grow only from approved cards, with holdouts isolated. Option 2 — a stronger local pre-trained model with RAG over a clean licensed corpus — stays on the roadmap, with the from-scratch v2 PoC preserved separately.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"[deck] saved {OUT} with {len(prs.slides)} slides")


if __name__ == "__main__":
    build()
