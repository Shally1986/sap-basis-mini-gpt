from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYNTH = ROOT / "knowledge" / "synthetic"
HOLDOUT = {"spool-printing-failure", "transport-import-failure", "hana-system-replication", "authorization-failures"}


def load_rows(name: str) -> list[dict]:
    with open(SYNTH / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_synthetic_dataset_integrity_and_holdout_split():
    train = load_rows("train.jsonl")
    test = load_rows("test_unseen_cards.jsonl")
    manifest = json.loads((SYNTH / "manifest.json").read_text(encoding="utf-8"))
    assert len(train) == 1693
    assert len(test) == 307
    assert len(train) + len(test) == 2000 == manifest["total_generated"]
    assert manifest["generator_counts"] == {"procedural": 1012, "opencode_free_model": 988}
    assert manifest["external_split_by_model"]["templates-v1"] == 1012
    for model in ("opencode-go/subq-savant-1.4-free", "opencode-go/iceman-contributor-free", "opencode-go/beam-contributor"):
        assert manifest["external_split_by_model"][model] > 250
    # No holdout card Q&A leaks into synthetic training.
    train_cards = {r["source_card_id"] for r in train}
    test_cards = {r["source_card_id"] for r in test}
    assert train_cards.isdisjoint(HOLDOUT)
    assert test_cards == HOLDOUT
    assert len(train_cards) == 22
    # Unique normalized questions.
    norm = [re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", r["question"].lower())).strip() for r in train + test]
    assert len(norm) == len(set(norm))
    # No invented SAP Note citations; every answer is non-trivial and grounded metadata is present.
    for r in train + test:
        assert r["synthetic"] is True
        assert r["generator"] in {"procedural", "opencode_free_model"}
        assert len(r["answer"]) >= 80
        assert len(r["question"]) >= 10
        assert not re.search(r"SAP\s*Note\s*\d+", r["answer"] + " " + r["question"], re.IGNORECASE)
    assert Counter(r["source_card_id"] for r in test)
