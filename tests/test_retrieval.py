from __future__ import annotations

import json
import re

from basisllm.retrieval import (
    REQUIRED_CARD_FIELDS,
    Retriever,
    extract_snippets,
    format_sources_markdown,
    load_cards,
    tokenize,
)


def test_knowledge_base_schema_and_safety():
    cards, meta = load_cards()
    assert len(cards) == 26
    assert meta["license"] == "MIT"
    ids = [c["id"] for c in cards]
    assert len(ids) == len(set(ids))
    for card in cards:
        for field in REQUIRED_CARD_FIELDS:
            assert field in card, f"{card.get('id')} missing {field}"
        assert card["checks"] and card["next_steps"] and card["tcodes"]
        joined = json.dumps(card, ensure_ascii=False)
        # No unverified SAP Note numbers are allowed in the curated knowledge base.
        assert not re.search(r"SAP\s*Note\s*\d+", joined, re.IGNORECASE), card["id"]
        assert "TODO" not in joined and "TBD" not in joined


def test_retrieval_hits_expected_cards():
    r = Retriever(use_dataset=False)
    cases = {
        "My background job was cancelled in SM37, what should I check?": "background-job-cancelled",
        "SM59 RFC connection test fails with logon error": "rfc-connection-failure",
        "Transport import in STMS fails with return code 8": "transport-import-failure",
        "SU53 shows a missing authorization object": "authorization-failures",
        "HANA memory usage is at 90% and alerts are firing": "memory-pressure-hana",
        "SMQ1 outbound queue stuck": "trfc-qrfc-queue-errors",
        "Spool request not printing in SP01": "spool-printing-failure",
        "High CPU consumption on HANA host": "high-cpu-usage",
    }
    citation_by_id = {doc.source_id: doc.citation for doc in r.curated_docs}
    for question, expected_id in cases.items():
        result = r.answer(question)
        assert result["grounded"] is True, question
        assert result["primary_source"] == citation_by_id[expected_id]
        assert result["sources"][0].doc.source_id == expected_id
        assert "[KB-" in result["answer_markdown"]
        assert "**Checks to run**" in result["answer_markdown"]
        assert "**Sources:**" in result["answer_markdown"]
        assert result["confidence"] in {"High", "Medium"}
        sources_md = format_sources_markdown(result)
        assert "Retrieved sources" in sources_md and "[KB-" in sources_md


def test_retrieval_off_topic_returns_no_answer():
    r = Retriever(use_dataset=False)
    for question in ("What is the best recipe for chocolate cake?", "Who won the football match yesterday?", ""):
        result = r.answer(question)
        assert result["grounded"] is False
        assert result["confidence"] == "None"
        assert result["sources"] == []
        assert "No reliable match" in result["answer_markdown"]


def test_dataset_only_extractive_answer_and_citations(tmp_path):
    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    rows = [
        {
            "id": "row_90001",
            "title": "Widget calibration frobnicator procedure",
            "response": "Frobnicator calibration requires measuring the widget baseline first.\n\nThen verify widget stability with the frobnicator gauge.",
        },
        {"id": "row_90002", "title": "Unrelated cooking notes", "response": "Simmer the sauce for ten minutes and add salt."},
    ]
    with open(data_dir / "train.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    r = Retriever(use_dataset=True, data_dir=data_dir, dataset_min_score=0.1, dataset_min_coverage=0.6)
    result = r.answer("widget frobnicator calibration")
    assert result["grounded"] is True
    assert result["primary_source"] == "[DS:row_90001]"
    assert result["confidence"] == "Medium"
    assert "[DS:row_90001]" in result["answer_markdown"]
    assert "extractive excerpt" in result["answer_markdown"]
    assert "local dataset" in format_sources_markdown(result).lower()


def test_extract_snippets_and_tokenize():
    text = "Unrelated paragraph here.\n\nSM37 job cancelled: read the job log and check ST22 for dumps.\n\nAnother unrelated paragraph."
    snippets = extract_snippets(text, tokenize("SM37 job cancelled ST22"), max_snippets=1, max_chars=200)
    assert len(snippets) == 1
    assert "SM37" in snippets[0] and "ST22" in snippets[0]
    assert tokenize("How do I check SM37 in the system?") == ["sm37", "system"]
