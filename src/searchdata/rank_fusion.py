"""Fixed reciprocal-rank fusion; no fitting on relevance judgments."""
from __future__ import annotations

from pathlib import Path

from searchdata.datasets import load_queries
from searchdata.freshstack import load_nuggets, nugget_metrics
from searchdata.metrics import evaluate, paired_bootstrap
from searchdata.storage import read_jsonl, utc_now, write_json, write_jsonl


def rrf(left: list[str], right: list[str], constant: int = 60) -> list[str]:
    if constant < 1 or len(left) != len(set(left)) or len(right) != len(set(right)):
        raise ValueError("Fusion requires unique lists and a positive rank constant")
    scores: dict[str, float] = {}
    for ranking in [left, right]:
        for rank, did in enumerate(ranking, 1):
            scores[did] = scores.get(did, 0.0) + 1.0 / (constant + rank)
    return sorted(scores, key=lambda did: (-scores[did], did))


def evaluate_fusion(dataset: Path, baseline: Path, reranked: Path, output: Path) -> dict:
    _, qrels = load_queries(dataset, "test")
    left = {r["query_id"]: [h["doc_id"] for h in r["hits"]] for r in read_jsonl(baseline / "rankings.jsonl")}
    right = {r["query_id"]: [h["doc_id"] for h in r["hits"]] for r in read_jsonl(reranked / "rankings.jsonl")}
    if left.keys() != right.keys() or left.keys() != qrels.keys():
        raise ValueError("Fusion queries differ")
    rankings = {qid: rrf(left[qid], right[qid])[:100] for qid in left}
    metrics, per_query = evaluate(qrels, rankings)
    nuggets = load_nuggets(dataset)
    support, rows = nugget_metrics(nuggets, rankings)
    base_support, base_rows = nugget_metrics(nuggets, left)
    summary = {"created_at": utc_now(), "method": "equal-rrf-bm25-cross-encoder",
               "constant": 60, "metrics": metrics, "support": support, "baseline_support": base_support,
               "comparisons": {field: paired_bootstrap(base_rows, rows, field) for field in
                               ['nugget_coverage@10', 'support_hit@10', 'complete_coverage@10']},
               "source_reranker": str(reranked.parent),
               "scope": "Fixed rank-fusion follow-up after initial LangChain diagnosis; exploratory there. No parameter search, no new model inference."}
    write_json(output / "summary.json", summary)
    write_jsonl(output / "per_query.jsonl", per_query)
    write_jsonl(output / "coverage_per_query.jsonl", rows)
    write_jsonl(output / "rankings.jsonl", ({"query_id": qid, "hits": [{"doc_id": did} for did in ranking]}
                                            for qid, ranking in rankings.items()))
    return summary
