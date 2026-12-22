"""Sync the curated KB into the public-safe static Hugging Face Space folder.

Generates ``spaces/hf_space/kb_data.js`` from ``knowledge/basis_kb.yaml`` and verifies that the
public Space folder contains no dataset/checkpoint artifacts.

Usage:
    python scripts/sync_public_space.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "knowledge" / "basis_kb.yaml"
SPACE = ROOT / "spaces" / "hf_space"
DST_YAML = SPACE / "basis_kb.yaml"
DST_JS = SPACE / "kb_data.js"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    SPACE.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SRC, DST_YAML)
    with open(SRC, encoding="utf-8") as f:
        kb = yaml.safe_load(f)
    json_text = json.dumps(kb, ensure_ascii=False, separators=(",", ":"))
    DST_JS.write_text("window.BASIS_KB = " + json_text + ";\n", encoding="utf-8")
    print(f"[space] synced {SRC.relative_to(ROOT)} -> {DST_YAML.relative_to(ROOT)} ({sha256(DST_YAML)[:12]})")
    print(f"[space] wrote {DST_JS.relative_to(ROOT)} with {len(kb['cards'])} cards ({DST_JS.stat().st_size:,} bytes)")
    prohibited = list(SPACE.rglob("*.pt")) + list(SPACE.rglob("*.parquet")) + list(SPACE.rglob("*.bin")) + list(SPACE.rglob("*.jsonl"))
    prohibited += [p for p in SPACE.rglob("*") if p.is_dir() and p.name.lower() == "data"]
    if prohibited:
        print("[space] ERROR: prohibited artifacts in public Space folder:", prohibited)
        sys.exit(1)
    print("[space] public-safe check passed: no .pt/.parquet/.bin/.jsonl/data artifacts")


if __name__ == "__main__":
    main()
