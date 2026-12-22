from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT / "spaces" / "hf_space"


def test_public_static_space_boundaries_and_kb_sync():
    for name in ("index.html", "styles.css", "grounding.js", "app.js", "kb_data.js", "basis_kb.yaml", "README.md"):
        assert (SPACE / name).exists(), f"missing {name}"
    for removed in ("app.py", "grounding.py", "requirements.txt"):
        assert not (SPACE / removed).exists(), f"{removed} should not be in the static Space"
    readme = (SPACE / "README.md").read_text(encoding="utf-8")
    assert re.search(r"^sdk:\s*static\s*$", readme, re.MULTILINE)
    assert re.search(r"^app_file:\s*index\.html\s*$", readme, re.MULTILINE)
    # KB copy must match the main curated KB exactly and kb_data.js must mirror it.
    assert hashlib.sha256((SPACE / "basis_kb.yaml").read_bytes()).hexdigest() == hashlib.sha256(
        (ROOT / "knowledge" / "basis_kb.yaml").read_bytes()
    ).hexdigest()
    kb_yaml = yaml.safe_load((SPACE / "basis_kb.yaml").read_text(encoding="utf-8"))
    kb_js_raw = (SPACE / "kb_data.js").read_text(encoding="utf-8").strip()
    assert kb_js_raw.startswith("window.BASIS_KB = ") and kb_js_raw.endswith(";")
    kb_js = json.loads(kb_js_raw[len("window.BASIS_KB = ") : -1])
    assert kb_js == kb_yaml and len(kb_js["cards"]) == 26
    # No local dataset, checkpoints, Python files or raw files in the public Space folder.
    files = [p for p in SPACE.rglob("*") if p.is_file()]
    assert not any(p.suffix in {".pt", ".parquet", ".bin", ".jsonl", ".py"} for p in files)
    assert not any("data" in [part.lower() for part in p.parts] for p in files)
    assert not any("__pycache__" in p.parts for p in files)
    # No external scripts/fonts/CDNs in the static page, and no torch/checkpoint logic.
    html = (SPACE / "index.html").read_text(encoding="utf-8")
    assert "http://" not in html and "https://cdn" not in html
    assert "load_checkpoint" not in html and "torch" not in html.lower()
    grounding_js = (SPACE / "grounding.js").read_text(encoding="utf-8")
    assert "data/processed" not in grounding_js and "BASIS_KB" in grounding_js


def test_public_js_retrieval_matches_curated_eval_suite(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    with open(ROOT / "knowledge" / "retrieval_eval.yaml", encoding="utf-8") as f:
        cases = yaml.safe_load(f)["cases"]
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
    proc = subprocess.run(
        [node, str(ROOT / "tests" / "check_public_space.cjs"), str(cases_path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
    )
    assert proc.returncode == 0, proc.stderr[:1000]
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data["curated"] == 52 and data["top1"] == 52, data["failures"]
    assert data["oos"] == 6 and data["oosOk"] == 6, data["failures"]
    assert data["failures"] == []
