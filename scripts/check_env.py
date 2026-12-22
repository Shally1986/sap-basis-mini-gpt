"""Verify the local environment: Python, PyTorch, CUDA/bf16 and key dependencies.

Usage:
    .venv\\Scripts\\python.exe scripts\\check_env.py
"""

from __future__ import annotations

import json
import platform
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    info: dict = {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "project_root": str(ROOT),
        "disk_free_c_gb": round(shutil.disk_usage("C:/").free / 1024**3, 1),
    }
    import torch

    info["torch_version"] = torch.__version__
    info["cuda_available"] = torch.cuda.is_available()
    info["torch_cuda_version"] = torch.version.cuda
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_vram_gb"] = round(props.total_memory / 1024**3, 2)
        info["gpu_compute_capability"] = f"{props.major}.{props.minor}"
        x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
        y = x @ x
        info["bf16_matmul_ok"] = bool(torch.isfinite(y.float()).all())
        info["free_vram_gb_at_check"] = round(torch.cuda.mem_get_info()[0] / 1024**3, 2)
    try:
        import gradio

        info["gradio_version"] = gradio.__version__
    except Exception as exc:  # pragma: no cover
        info["gradio_version"] = f"import error: {exc}"
    try:
        import pptx

        info["python_pptx_version"] = pptx.__version__
    except Exception as exc:  # pragma: no cover
        info["python_pptx_version"] = f"import error: {exc}"
    import pandas

    info["pandas_version"] = pandas.__version__
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
