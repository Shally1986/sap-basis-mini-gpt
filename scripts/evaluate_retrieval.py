"""Evaluate the retrieval-grounded Basis helper on the curated evaluation questions.

Usage:
    .venv\\Scripts\\python.exe scripts\\evaluate_retrieval.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from basisllm.retrieval import Retriever  # noqa: E402
from basisllm.utils import write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval-grounded answers.")
    parser.add_argument("--eval-file", default=str(ROOT / "knowledge" / "retrieval_eval.yaml"))
    parser.add_argument("--kb", default=str(ROOT / "knowledge" / "basis_kb.yaml"))
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "processed"))
    parser.add_argument("--no-dataset", action="store_true")
    parser.add_argument("--out", default=str(ROOT / "reports" / "retrieval_eval.json"))
    args = parser.parse_args()

    with open(args.eval_file, encoding="utf-8") as f:
        eval_data = yaml.safe_load(f)
    cases = eval_data["cases"]

    t0 = time.perf_counter()
    retriever = Retriever(kb_path=args.kb, data_dir=args.data_dir, use_dataset=not args.no_dataset)
    index_seconds = time.perf_counter() - t0
    id_to_citation = {doc.source_id: doc.citation for doc in retriever.curated_docs}

    per_case = []
    curated_cases = [c for c in cases if c.get("type") == "curated"]
    oos_cases = [c for c in cases if c.get("type") == "out_of_scope"]

    for case in cases:
        question = case["question"]
        expected = case.get("expected")
        case_type = case.get("type", "curated")
        t1 = time.perf_counter()
        result = retriever.answer(question)
        elapsed_ms = round((time.perf_counter() - t1) * 1000, 2)
        curated_ranking = retriever.search(question, top_k=5, source_type="curated")
        expected_citation = id_to_citation.get(expected) if expected else None
        rank = None
        if expected_citation:
            for i, h in enumerate(curated_ranking, start=1):
                if h.doc.citation == expected_citation:
                    rank = i
                    break
        primary = result.get("primary_source")
        entry = {
            "question": question,
            "type": case_type,
            "expected": expected,
            "expected_citation": expected_citation,
            "rank_in_curated_top5": rank,
            "retrieval_top1_correct": bool(expected and rank == 1),
            "retrieval_top3_correct": bool(expected and rank is not None and rank <= 3),
            "grounded": bool(result.get("grounded")),
            "confidence": result.get("confidence"),
            "primary_source": primary,
            "primary_matches_expected": bool(expected and primary == expected_citation),
            "top_curated": [
                {"citation": h.doc.citation, "id": h.doc.source_id, "score": round(h.score, 3), "coverage": round(h.coverage, 3)}
                for h in curated_ranking[:3]
            ],
            "sources": [h.doc.citation for h in result.get("sources", [])],
            "elapsed_ms": elapsed_ms,
            "passed": (
                bool(expected and primary == expected_citation and result.get("grounded"))
                if case_type == "curated"
                else bool(not result.get("grounded") and not result.get("sources"))
            ),
        }
        per_case.append(entry)

    n_cur = max(1, len(curated_cases))
    cur_results = [e for e in per_case if e["type"] == "curated"]
    top1 = sum(e["retrieval_top1_correct"] for e in cur_results) / n_cur
    top3 = sum(e["retrieval_top3_correct"] for e in cur_results) / n_cur
    mrr = sum(1.0 / e["rank_in_curated_top5"] for e in cur_results if e["rank_in_curated_top5"]) / n_cur
    answer_acc = sum(e["passed"] for e in cur_results) / n_cur
    oos_results = [e for e in per_case if e["type"] == "out_of_scope"]
    oos_no_match = sum(1 for e in oos_results if e["passed"]) / max(1, len(oos_results))

    summary = {
        "cases_total": len(cases),
        "curated_cases": len(curated_cases),
        "out_of_scope_cases": len(oos_cases),
        "kb_cards": retriever.curated_count,
        "dataset_sections_indexed": retriever.dataset_count,
        "dataset_enabled": not args.no_dataset,
        "thresholds": {
            "curated_min_score": retriever.min_score,
            "curated_high_score": retriever.high_score,
            "dataset_min_score": retriever.dataset_min_score,
            "dataset_min_coverage": retriever.dataset_min_coverage,
        },
        "index_build_seconds": round(index_seconds, 2),
        "mean_answer_ms": round(sum(e["elapsed_ms"] for e in per_case) / max(1, len(per_case)), 2),
        "metrics": {
            "curated_top1_accuracy": round(top1, 4),
            "curated_top3_accuracy": round(top3, 4),
            "curated_mrr": round(mrr, 4),
            "grounded_answer_accuracy": round(answer_acc, 4),
            "out_of_scope_no_match_rate": round(oos_no_match, 4),
        },
        "cases": per_case,
    }
    out_path = Path(args.out)
    write_json(out_path, summary)
    print(f"[retrieval-eval] {len(curated_cases)} curated cases + {len(oos_cases)} out-of-scope cases")
    print(f"[retrieval-eval] KB cards={retriever.curated_count}, dataset sections={retriever.dataset_count}, index={index_seconds:.2f}s")
    print(f"[retrieval-eval] top-1={top1:.3f} top-3={top3:.3f} MRR={mrr:.3f} grounded-answer-acc={answer_acc:.3f} OOS-no-match={oos_no_match:.3f}")
    failures = [e for e in per_case if not e["passed"]]
    if failures:
        print("[retrieval-eval] failures:")
        for e in failures:
            print("  -", e["type"], "| expected", e["expected"], "| got", e["primary_source"], "| conf", e["confidence"], "|", e["question"])
    print(f"[retrieval-eval] saved {out_path}")


if __name__ == "__main__":
    main()
