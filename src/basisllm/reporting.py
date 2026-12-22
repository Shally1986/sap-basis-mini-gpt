"""Generate charts and a consolidated summary from training/evaluation reports."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .utils import read_json, resolve_path, write_json  # noqa: E402


def plot_training_curves(training_reports: dict[str, dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)
    colors = {"mini": "#0f766e", "base": "#1d4ed8"}
    for name, rep in training_reports.items():
        color = colors.get(name, None)
        train = rep.get("train_history", [])
        evals = rep.get("eval_history", [])
        if train:
            steps = [t["step"] for t in train]
            losses = [t["loss"] for t in train]
            # Lightly smooth noisy step losses with an exponential moving average.
            smoothed = []
            ema = None
            for value in losses:
                ema = value if ema is None else 0.85 * ema + 0.15 * value
                smoothed.append(ema)
            axes[0].plot(steps, losses, alpha=0.18, color=color, linewidth=0.8)
            axes[0].plot(steps, smoothed, label=f"{name} train (EMA)", color=color, linewidth=2.0)
        if evals:
            e_steps = [e["step"] for e in evals]
            e_losses = [e["val_loss"] for e in evals]
            axes[0].plot(e_steps, e_losses, marker="o", markersize=4, label=f"{name} validation", color=color, linestyle="--")
            best = rep.get("best", {})
            if best:
                axes[0].scatter([best["step"]], [best["val_loss"]], marker="*", s=160, color="#f59e0b", zorder=5)
            axes[1].plot(e_steps, [e["val_ppl"] for e in evals], marker="o", markersize=5, label=f"{name} val ppl", color=color)
            if best:
                axes[1].scatter([best["step"]], [best["val_ppl"]], marker="*", s=160, color="#f59e0b", zorder=5,
                                label=f"{name} best ({best['val_ppl']:.2f})")
    axes[0].set_title("Training and validation loss")
    axes[0].set_xlabel("Optimizer step")
    axes[0].set_ylabel("Cross-entropy loss (assistant tokens)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    axes[1].set_title("Validation perplexity")
    axes[1].set_xlabel("Optimizer step")
    axes[1].set_ylabel("Perplexity")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.suptitle("BasisMini — from-scratch training runs", fontsize=14, fontweight="bold")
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
    colors = ["#0f766e", "#1d4ed8", "#b45309", "#7c3aed"]
    x = range(len(names))
    axes[0].bar(x, params, color=colors[: len(names)])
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
    axes[1].set_title("Held-out perplexity")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("BasisMini — model comparison", fontsize=14, fontweight="bold")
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
    axes[0].set_title("Largest section-number groups")
    axes[0].grid(axis="x", alpha=0.25)
    names = list(splits.keys())
    vals = [splits[n] for n in names]
    axes[1].bar(names, vals, color=["#0f766e", "#f59e0b", "#1d4ed8"][: len(names)])
    for i, v in enumerate(vals):
        axes[1].text(i, v + max(vals) * 0.02, str(v), ha="center", fontsize=9)
    axes[1].set_ylabel("Cleaned sections")
    axes[1].set_title("Group-aware split (whole section groups)")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Dataset overview — orkungedik/SAP-basis-dataset (audited locally)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def build_report_summary(run_names: list[str] | None = None) -> dict:
    reports_dir = resolve_path("reports")
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    training: dict[str, dict] = {}
    evals: dict[str, dict] = {}
    for path in sorted(reports_dir.glob("training_*.json")):
        name = path.stem.replace("training_", "")
        if run_names and name not in run_names:
            continue
        training[name] = read_json(path)
    for path in sorted(reports_dir.glob("eval_*.json")):
        name = path.stem.replace("eval_", "")
        if run_names and name not in run_names:
            continue
        evals[name] = read_json(path)
    data_stats_path = reports_dir / "data_stats.json"
    data_stats = read_json(data_stats_path) if data_stats_path.exists() else {}
    tokenizer_stats_path = reports_dir / "tokenizer_stats.json"
    tokenizer_stats = read_json(tokenizer_stats_path) if tokenizer_stats_path.exists() else {}

    if training:
        plot_training_curves(training, figures_dir / "training_curves.png")
    if evals and training:
        plot_model_comparison(evals, training, figures_dir / "model_comparison.png")
    if data_stats:
        plot_data_overview(data_stats, figures_dir / "data_overview.png")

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
            }
            for n, r in training.items()
        },
        "evaluation": {n: {"splits": r.get("splits", {}), "checkpoint_step": r.get("checkpoint_step")} for n, r in evals.items()},
        "data": data_stats,
        "tokenizer": tokenizer_stats,
    }
    write_json(reports_dir / "summary.json", summary)
    return summary
