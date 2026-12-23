"""Training entry point for the from-scratch GPT."""

from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from .data import PackedChatDataset
from .model import GPT, GPTConfig, count_parameters
from .utils import display_path, pick_device, resolve_path, set_seed, write_json


def load_yaml(path: str | Path) -> dict:
    with open(resolve_path(path), encoding="utf-8") as f:
        return yaml.safe_load(f)


def autocast_context(device: str, dtype: str):
    if device.startswith("cuda") and dtype == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def lr_for_step(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr_ratio: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    if step >= total_steps:
        return base_lr * min_lr_ratio
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / denom))
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * coeff)


@torch.no_grad()
def evaluate(model: GPT, loader: DataLoader, device: str, dtype: str) -> tuple[float, float, int]:
    """Return token-weighted mean loss, perplexity and number of scored tokens."""
    model.eval()
    loss_sum = 0.0
    token_count = 0
    use_amp = device.startswith("cuda") and dtype == "bf16"
    for x, y, mask in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        n = int(mask.sum().item())
        if n == 0:
            continue
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, loss, _ = model(x, targets=y, loss_mask=mask)
        loss_sum += float(loss.item()) * n
        token_count += n
    mean_loss = loss_sum / max(1, token_count)
    ppl = math.exp(min(mean_loss, 50.0))
    return mean_loss, ppl, token_count


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)


def save_checkpoint(
    path: Path,
    model: GPT,
    model_config: dict,
    train_config: dict,
    step: int,
    epoch: int,
    val_loss: float,
    val_ppl: float,
    run_name: str,
) -> None:
    payload = {
        "model_config": model_config,
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "step": int(step),
        "epoch": int(epoch),
        "val_loss": float(val_loss),
        "val_ppl": float(val_ppl),
        "run_name": str(run_name),
        "train_config": train_config,
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def train_from_config(config_path: str | Path) -> dict:
    cfg = load_yaml(config_path)
    run_name = str(cfg["name"])
    model_cfg = copy.deepcopy(cfg["model"])
    train_cfg = copy.deepcopy(cfg["train"])
    data_cfg = copy.deepcopy(cfg["data"])

    seed = int(train_cfg.get("seed", 1337))
    set_seed(seed)
    device = pick_device(str(train_cfg.get("device", "auto")))
    dtype = str(train_cfg.get("dtype", "bf16"))
    if dtype not in {"bf16", "fp32"}:
        raise ValueError("dtype must be 'bf16' or 'fp32'")

    data_dir = resolve_path(data_cfg["data_dir"])
    tokenizer_path = resolve_path(data_cfg["tokenizer_path"])
    out_dir = resolve_path(train_cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = resolve_path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    run_log_dir = resolve_path("runs") / run_name
    run_log_dir.mkdir(parents=True, exist_ok=True)

    from .tokenizer import ByteBPETokenizer

    tokenizer = ByteBPETokenizer.from_file(tokenizer_path)
    model_cfg["vocab_size"] = tokenizer.vocab_size
    model_cfg.setdefault("block_size", 1024)
    block_size = int(model_cfg["block_size"])

    train_ds = PackedChatDataset(data_dir / "train.jsonl", tokenizer, block_size=block_size)
    val_ds = PackedChatDataset(data_dir / "val.jsonl", tokenizer, block_size=block_size)

    batch_size = int(train_cfg.get("batch_size", 16))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=device.startswith("cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        pin_memory=device.startswith("cuda"),
    )

    gpt_config = GPTConfig.from_dict(model_cfg)
    model = GPT(gpt_config).to(device)
    n_params = count_parameters(model)
    params_millions = n_params / 1e6
    print(f"[model] {run_name}: {n_params:,} parameters ({params_millions:.2f}M), config={gpt_config.to_dict()}")

    max_epochs = int(train_cfg.get("max_epochs", 8))
    steps_per_epoch = len(train_loader)
    total_steps = max_epochs * steps_per_epoch
    warmup_steps = min(int(train_cfg.get("warmup_steps", 40)), max(0, total_steps - 1))
    base_lr = float(train_cfg.get("lr", 6e-4))
    min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.1))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    eval_interval = max(1, int(train_cfg.get("eval_interval", 40)))
    patience = int(train_cfg.get("patience", 3))
    log_every = max(1, int(train_cfg.get("log_every", 10)))
    optimizer = build_optimizer(model, base_lr, float(train_cfg.get("weight_decay", 0.1)))

    # Copy tokenizer next to checkpoints so each checkpoint directory is self-contained.
    tok_dst = (out_dir / "tokenizer.json").resolve()
    if tokenizer_path.resolve() != tok_dst:
        shutil.copyfile(tokenizer_path, tok_dst)

    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU"
    hardware = {
        "device": device,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "dtype": dtype,
        "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
        if device.startswith("cuda")
        else None,
    }
    print(f"[setup] device={device} ({gpu_name}), dtype={dtype}, params={params_millions:.2f}M")
    print(f"[data] train: {train_ds.stats}")
    print(f"[data] val:   {val_ds.stats}")
    print(f"[train] steps/epoch={steps_per_epoch}, total_steps={total_steps}, batch_size={batch_size}")

    metrics_path = run_log_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    def log_event(event: dict) -> None:
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

    initial_val_loss, initial_val_ppl, _ = evaluate(model, val_loader, device, dtype)
    print(f"[eval] step 0 | val_loss={initial_val_loss:.4f} | val_ppl={initial_val_ppl:.2f}")
    eval_history = [{"step": 0, "epoch": 0, "val_loss": initial_val_loss, "val_ppl": initial_val_ppl}]
    log_event({"type": "eval", **eval_history[-1]})
    best_val_loss = initial_val_loss
    best_val_ppl = initial_val_ppl
    best_step = 0
    best_epoch = 0
    save_checkpoint(
        out_dir / "best.pt",
        model,
        gpt_config.to_dict(),
        train_cfg,
        step=0,
        epoch=0,
        val_loss=best_val_loss,
        val_ppl=best_val_ppl,
        run_name=run_name,
    )
    save_checkpoint(
        out_dir / "latest.pt",
        model,
        gpt_config.to_dict(),
        train_cfg,
        step=0,
        epoch=0,
        val_loss=initial_val_loss,
        val_ppl=initial_val_ppl,
        run_name=run_name,
    )

    train_history: list[dict] = []
    step = 0
    stale_evals = 0
    stop_reason = "max_epochs"
    start_time = time.perf_counter()
    epoch = 0
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, max_epochs + 1):
        model.train()
        for x, y, mask in train_loader:
            step_start = time.perf_counter()
            lr = lr_for_step(step, total_steps, warmup_steps, base_lr, min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.startswith("cuda") and dtype == "bf16")):
                _, loss, _ = model(x, targets=y, loss_mask=mask)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item())
            optimizer.step()
            step += 1
            step_time = time.perf_counter() - step_start
            tokens_per_sec = (batch_size * block_size) / max(step_time, 1e-9)
            train_loss = float(loss.item())
            entry = {
                "step": step,
                "epoch": epoch,
                "loss": train_loss,
                "lr": lr,
                "grad_norm": grad_norm,
                "tokens_per_sec": tokens_per_sec,
            }
            train_history.append(entry)
            if step == 1 or step % log_every == 0:
                print(
                    f"[train] step {step}/{total_steps} | epoch {epoch} | loss={train_loss:.4f} "
                    f"| lr={lr:.6f} | grad={grad_norm:.2f} | tok/s={tokens_per_sec:,.0f}",
                    flush=True,
                )
            log_event({"type": "train", **entry})

            should_eval = step % eval_interval == 0 or step == total_steps
            if should_eval:
                val_loss, val_ppl, _ = evaluate(model, val_loader, device, dtype)
                print(f"[eval] step {step} | val_loss={val_loss:.4f} | val_ppl={val_ppl:.2f}", flush=True)
                eval_entry = {"step": step, "epoch": epoch, "val_loss": val_loss, "val_ppl": val_ppl}
                eval_history.append(eval_entry)
                log_event({"type": "eval", **eval_entry})
                save_checkpoint(
                    out_dir / "latest.pt",
                    model,
                    gpt_config.to_dict(),
                    train_cfg,
                    step=step,
                    epoch=epoch,
                    val_loss=val_loss,
                    val_ppl=val_ppl,
                    run_name=run_name,
                )
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_val_ppl = val_ppl
                    best_step = step
                    best_epoch = epoch
                    stale_evals = 0
                    save_checkpoint(
                        out_dir / "best.pt",
                        model,
                        gpt_config.to_dict(),
                        train_cfg,
                        step=step,
                        epoch=epoch,
                        val_loss=val_loss,
                        val_ppl=val_ppl,
                        run_name=run_name,
                    )
                    print(f"[eval] new best checkpoint at step {step}", flush=True)
                else:
                    stale_evals += 1
                    if patience > 0 and stale_evals >= patience:
                        stop_reason = "early_stopping"
                        print(f"[train] early stopping after {stale_evals} evals without improvement", flush=True)
                        break
        if stop_reason == "early_stopping":
            break

    wall_time = time.perf_counter() - start_time
    tokens_seen = step * batch_size * block_size
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / 1024**2, 1) if device.startswith("cuda") else None
    )
    summary = {
        "run_name": run_name,
        "status": "completed" if stop_reason == "max_epochs" else "early_stopped",
        "stop_reason": stop_reason,
        "config_path": display_path(config_path),
        "hardware": hardware,
        "model_config": gpt_config.to_dict(),
        "model_parameters": n_params,
        "model_parameters_millions": round(params_millions, 3),
        "train_config": train_cfg,
        "optimizer": {
            "name": "AdamW",
            "betas": [0.9, 0.95],
            "eps": 1e-8,
            "weight_decay": float(train_cfg.get("weight_decay", 0.1)),
        },
        "tokenizer": {
            "vocab_size": tokenizer.vocab_size,
            "merges": len(tokenizer.merges),
            "special_tokens": tokenizer.special_tokens,
        },
        "data_stats": {"train": train_ds.stats, "val": val_ds.stats},
        "steps_per_epoch": steps_per_epoch,
        "total_steps_planned": total_steps,
        "steps_completed": step,
        "epochs_completed": epoch,
        "best": {
            "step": best_step,
            "epoch": best_epoch,
            "val_loss": best_val_loss,
            "val_ppl": best_val_ppl,
        },
        "eval_history": eval_history,
        "train_history": train_history,
        "wall_time_sec": round(wall_time, 2),
        "tokens_seen": tokens_seen,
        "tokens_per_sec_avg": round(tokens_seen / max(wall_time, 1e-9), 1),
        "peak_vram_mb": peak_vram_mb,
        "checkpoints": {
            "best": display_path(out_dir / "best.pt"),
            "latest": display_path(out_dir / "latest.pt"),
        },
    }
    report_path = reports_dir / f"training_{run_name}.json"
    write_json(report_path, summary)
    print(
        f"[done] {run_name}: best val_loss={best_val_loss:.4f}, val_ppl={best_val_ppl:.2f} "
        f"at step {best_step}; {wall_time:.1f}s; peak VRAM={peak_vram_mb} MB",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BasisMini from a YAML config.")
    parser.add_argument("--config", required=True, help="Path to a YAML config, e.g. configs/mini.yaml")
    args = parser.parse_args()
    train_from_config(args.config)


if __name__ == "__main__":
    main()
