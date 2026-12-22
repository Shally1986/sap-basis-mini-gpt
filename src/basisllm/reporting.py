"""Generate charts and a consolidated summary from training, evaluation and retrieval reports."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .utils import read_json, resolve_path, write_json  # noqa: E402

COLORS = {"mini": "#0f766e", "base": "#1d4ed8"}


def plot_training_curves(training_reports: dict[str, dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)
    for name, rep in training_reports.items():
        color = COLORS.get(name)
        train = rep.get("train_history", [])
        evals = rep.get("eval_history", [])
        if train:
            steps = [t["step"] for t in train]
            losses = [t["loss"] for t in train]
            smoothed = []
            ema = None
            for value in losses:
                ema = value if ema is None else 0.85 * ema + 0.15 * value
                smoothed.append(ema)
            axes[0].plot(steps, losses, alpha=0.16, color=color, linewidth=0.8)
            axes[0].plot(steps, smoothed, label=f"{name} train (EMA)", color=color, linewidth=2.0)
        if evals:
            e_steps = [e["step"] for e in evals]
            axes[0].plot(e_steps, [e["val_loss"] for e in evals], marker="o", markersize=4,
                         label=f"{name} validation", color=color, linestyle="--")
            best = rep.get("best", {})
            if best:
                axes[0].scatter([best["step"]], [best["val_loss"]], marker="*", s=170, color="#f59e0b", zorder=5)
            axes[1].plot(e_steps, [e["val_ppl"] for e in evals], marker="o", markersize=5,
                         label=f"{name} val ppl", color=color)
            if best:
                axes[1].scatter([best["step"]], [best["val_ppl"]], marker="*", s=170, color="#f59e0b", zorder=5,
                                label=f"{name} best ({best['val_ppl']:.2f})")
    axes[0].set_title("Training and validation loss (v2)")
    axes[0].set_xlabel("Optimizer step")
    axes[0].set_ylabel("Cross-entropy loss (assistant tokens)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    axes[1].set_title("Validation perplexity (v2)")
    axes[1].set_xlabel("Optimizer step")
    axes[1].set_ylabel("Perplexity")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.suptitle("BasisMini v2 — full-data + synthetic Q&A training runs", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(eval_reports: dict[str, dict], training_reports: dict[str, dict], out_path: Path) -> None:
    names = list(eval_reports.keys())
    if not names:
        return
    params = [training_reports.get(n, {}).get("model_parameters_millions", 0) for n in names]
    val_ppl = [eval_reports[n].get("splits", {}).get("val", {}).get("perplexity", 0) for n in names]
    test_ppl = [eval_reports[n].get("splits", {}).get("test", {}).get("perplexity", 0) for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), dpi=160)
    cs = ["#0f766e", "#1d4ed8", "#b45309", "#7c3aed"]
    x = range(len(names))
    axes[0].bar(x, params, color=cs[: len(names)])
    axes[0].set_xticks(list(x), names)
    axes[0].set_ylabel("Parameters (millions)")
    axes[0].set_title("Model size")
    for i, p in enumerate(params):
        axes[0].text(i, p + max(params) * 0.015, f"{p:.2f}M", ha="center", fontsize=9)
    axes[0].grid(axis="y", alpha=0.25)

    width = 0.36
    xs = list(x)
    axes[1].bar([i - width / 2 for i in xs], val_ppl, width=width, label="Validation", color="#0f766e")
    axes[1].bar([i + width / 2 for i in xs], test_ppl, width=width, label="Test", color="#f59e0b")
    axes[1].set_xticks(xs, names)
    axes[1].set_ylabel("Perplexity (lower is better)")
    axes[1].set_title("Held-out real-section perplexity (v2)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("BasisMini v2 — model comparison", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_data_overview(data_stats: dict, out_path: Path) -> None:
    groups = data_stats.get("top_groups", [])
    if not groups:
        return
    labels = [c[0] for c in groups][::-1]
    counts = [c[1] for c in groups][::-1]
    splits = data_stats.get("split_counts", {})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=160)
    axes[0].barh(labels, counts, color="#124e78")
    axes[0].set_xlabel("Cleaned sections")
    axes[0].set_title("Largest section-number groups (all rows, no length cap)")
    axes[0].grid(axis="x", alpha=0.25)
    names = list(splits.keys())
    vals = [splits[n] for n in names]
    axes[1].bar(names, vals, color=["#0f766e", "#f59e0b", "#1d4ed8"][: len(names)])
    for i, v in enumerate(vals):
        axes[1].text(i, v + max(vals) * 0.02, str(v), ha="center", fontsize=9)
    axes[1].set_ylabel("Cleaned sections")
    axes[1].set_title("Group-aware split (whole section groups)")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Dataset overview — orkungedik/SAP-basis-dataset (v2, all 3,577 kept sections)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_results_overview(
    v1_summary: dict,
    v2_eval: dict[str, dict],
    synth_eval: dict[str, dict],
    retrieval_eval: dict,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=160)

    # Panel 1: v1 vs v2 real held-out test perplexity
    names = ["mini", "base"]
    v1_test = [v1_summary.get("v1_evaluation", {}).get(n, {}).get("test_ppl", 0) for n in names]
    v2_test = [v2_eval.get(n, {}).get("splits", {}).get("test", {}).get("perplexity", 0) for n in names]
    x = range(len(names))
    w = 0.36
    axes[0].bar([i - w / 2 for i in x], v1_test, width=w, label="v1 (3,456 sections, cap 12k)", color="#94a3b8")
    axes[0].bar([i + w / 2 for i in x], v2_test, width=w, label="v2 (3,577 sections + synthetic Q&A)", color="#0f766e")
    for i, (a, b) in enumerate(zip(v1_test, v2_test)):
        axes[0].text(i - w / 2, a + 0.3, f"{a:.1f}", ha="center", fontsize=8)
        axes[0].text(i + w / 2, b + 0.3, f"{b:.1f}", ha="center", fontsize=8)
    axes[0].set_xticks(list(x), names)
    axes[0].set_ylabel("Test perplexity (lower is better)")
    axes[0].set_title("Real held-out sections: v1 vs v2")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: synthetic unseen-card Q&A perplexity (v2)
    syn_ppl = [synth_eval.get(n, {}).get("splits", {}).get("test", {}).get("perplexity", 0) for n in names]
    axes[1].bar(names, syn_ppl, color=["#0f766e", "#1d4ed8"])
    for i, val in enumerate(syn_ppl):
        axes[1].text(i, val + 0.8, f"{val:.1f}", ha="center", fontsize=9)
    axes[1].set_ylabel("Perplexity (lower is better)")
    axes[1].set_title("v2 tiny LLM on synthetic Q&A\nfrom 4 unseen cards")
    axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: retrieval-grounded helper metrics
    m = retrieval_eval.get("metrics", {})
    labels = ["Top-1", "Top-3", "MRR", "Answer\nacc.", "OOS\nno-match"]
    vals = [
        m.get("curated_top1_accuracy", 0),
        m.get("curated_top3_accuracy", 0),
        m.get("curated_mrr", 0),
        m.get("grounded_answer_accuracy", 0),
        m.get("out_of_scope_no_match_rate", 0),
    ]
    axes[2].bar(labels, vals, color=["#0f766e", "#0f766e", "#0f766e", "#1d4ed8", "#f59e0b"])
    axes[2].set_ylim(0, 1.12)
    for i, val in enumerate(vals):
        axes[2].text(i, val + 0.03, f"{val * 100:.0f}%", ha="center", fontsize=9)
    axes[2].set_ylabel("Score")
    axes[2].set_title("Retrieval-grounded helper\n(52 curated + 6 out-of-scope cases)")
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle("BasisMini — combined results: grounded retrieval vs from-scratch LLM", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _v1_block(reports_dir: Path) -> dict:
    v1_dir = reports_dir / "v1"
    out: dict = {"v1_training": {}, "v1_evaluation": {}}
    if not v1_dir.exists():
        return out
    for name in ("mini", "base"):
        tp = v1_dir / f"training_{name}.json"
        ep = v1_dir / f"eval_{name}.json"
        if tp.exists():
            r = read_json(tp)
            out["v1_training"][name] = {
                "params_m": r.get("model_parameters_millions"),
                "best": r.get("best"),
                "wall_time_sec": r.get("wall_time_sec"),
                "tokens_seen": r.get("tokens_seen"),
            }
        if ep.exists():
            r = read_json(ep)
            splits = r.get("splits", {})
            out["v1_evaluation"][name] = {
                "val_ppl": splits.get("val", {}).get("perplexity"),
                "test_ppl": splits.get("test", {}).get("perplexity"),
                "val_loss": splits.get("val", {}).get("loss"),
                "test_loss": splits.get("test", {}).get("loss"),
            }
    return out


def build_report_summary() -> dict:
    reports_dir = resolve_path("reports")
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    training: dict[str, dict] = {}
    evals: dict[str, dict] = {}
    synth_evals: dict[str, dict] = {}
    for name in ("mini", "base"):
        tp = reports_dir / f"training_{name}.json"
        ep = reports_dir / f"eval_{name}.json"
        sp = reports_dir / f"eval_synth_{name}.json"
        if tp.exists():
            training[name] = read_json(tp)
        if ep.exists():
            evals[name] = read_json(ep)
        if sp.exists():
            synth_evals[name] = read_json(sp)
    data_stats = read_json(reports_dir / "data_stats.json") if (reports_dir / "data_stats.json").exists() else {}
    tokenizer_stats = read_json(reports_dir / "tokenizer_stats.json") if (reports_dir / "tokenizer_stats.json").exists() else {}
    retrieval_eval = read_json(reports_dir / "retrieval_eval.json") if (reports_dir / "retrieval_eval.json").exists() else {}
    training_data = read_json(reports_dir / "training_data_v2.json") if (reports_dir / "training_data_v2.json").exists() else {}
    v1 = _v1_block(reports_dir)

    if training:
        plot_training_curves(training, figures_dir / "training_curves.png")
    if evals and training:
        plot_model_comparison(evals, training, figures_dir / "model_comparison.png")
    if data_stats:
        plot_data_overview(data_stats, figures_dir / "data_overview.png")
    if v1.get("v1_evaluation") and evals and retrieval_eval:
        plot_results_overview(v1, evals, synth_evals, retrieval_eval, figures_dir / "results_overview.png")

    summary = {
        "training": {
            n: {
                "params_m": r.get("model_parameters_millions"),
                "best": r.get("best"),
                "wall_time_sec": r.get("wall_time_sec"),
                "tokens_seen": r.get("tokens_seen"),
                "tokens_per_sec_avg": r.get("tokens_per_sec_avg"),
                "peak_vram_mb": r.get("peak_vram_mb"),
                "status": r.get("status"),
                "steps_completed": r.get("steps_completed"),
                "hardware": r.get("hardware"),
                "model_config": r.get("model_config"),
                "data_stats": r.get("data_stats"),
            }
            for n, r in training.items()
        },
        "evaluation": {n: {"splits": r.get("splits", {}), "checkpoint_step": r.get("checkpoint_step")} for n, r in evals.items()},
        "synthetic_unseen_card_evaluation": {
            n: {"splits": r.get("splits", {}), "checkpoint_step": r.get("checkpoint_step")} for n, r in synth_evals.items()
        },
        "retrieval_evaluation": {
            "metrics": retrieval_eval.get("metrics", {}),
            "cases_total": retrieval_eval.get("cases_total"),
            "curated_cases": retrieval_eval.get("curated_cases"),
            "out_of_scope_cases": retrieval_eval.get("out_of_scope_cases"),
            "kb_cards": retrieval_eval.get("kb_cards"),
            "dataset_sections_indexed": retrieval_eval.get("dataset_sections_indexed"),
        },
        "training_data_v2": training_data,
        "data": data_stats,
        "tokenizer": tokenizer_stats,
        **v1,
    }
    write_json(reports_dir / "summary.json", summary)
    return summary
