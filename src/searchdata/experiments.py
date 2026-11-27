from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np

from searchdata.datasets import load_documents, load_queries, read_source
from searchdata.metrics import evaluate, paired_bootstrap
from searchdata.retrieval import BM25Index
from searchdata.storage import utc_now, write_json, write_jsonl


def run_bm25(
    dataset: Path, corpus: Path, output: Path, split: str = "test", top_k: int = 100,
    tokenizer_mode: str = "plain",
) -> dict:
    if top_k < 100:
        raise ValueError("This experiment reports Recall@100 and requires top_k >= 100")
    queries, qrels = load_queries(dataset, split)
    documents = load_documents(corpus)
    index = BM25Index(documents, tokenizer_mode=tokenizer_mode)
    # Warm up separately; reported timings cover tokenization, BM25 scoring and ranking.
    index.search(next(iter(queries.values())), top_k)
    latencies, rankings, run_rows = [], {}, []
    for number, (query_id, text) in enumerate(queries.items(), 1):
        start = time.perf_counter()
        hits = index.search(text, top_k)
        latency = (time.perf_counter() - start) * 1000
        latencies.append(latency)
        rankings[query_id] = [hit["doc_id"] for hit in hits]
        run_rows.append({"query_id": query_id, "latency_ms": latency, "hits": hits})
        if number % 25 == 0:
            print(f"BM25 evaluated {number}/{len(queries)} queries", flush=True)
    aggregate, per_query = evaluate(qrels, rankings)
    present = {row["doc_id"] for row in documents}
    positive_pairs = [
        (qid, doc_id) for qid, docs in qrels.items() for doc_id, grade in docs.items() if grade > 0
    ]
    summary = {
        "created_at": utc_now(),
        "method": "bm25-local",
        "split": split,
        "dataset_path": str(dataset.resolve()),
        "corpus_path": str(corpus.resolve()),
        "source": read_source(dataset),
        "corpus_documents": len(documents),
        "positive_qrels": len(positive_pairs),
        "positive_qrels_missing_from_corpus": sum(
            doc_id not in present for _, doc_id in positive_pairs
        ),
        "metrics": aggregate,
        "parameters": index.parameters,
        "parameters_selected_on": "Predeclared defaults; no test-set tuning",
        "performance": {
            "index_build_seconds": index.build_seconds,
            "query_latency_p50_ms": float(np.quantile(latencies, 0.5)),
            "query_latency_p95_ms": float(np.quantile(latencies, 0.95)),
            "query_latency_p99_ms": float(np.quantile(latencies, 0.99)),
            "queries_per_second_serial": len(latencies) / (sum(latencies) / 1000),
            "scope": "Single-process warm in-memory BM25: query tokenization + scoring + ranking. Excludes corpus loading, index construction, network and concurrent queueing.",
        },
        "runtime": {"python": platform.python_version(), "platform": platform.platform()},
        "judgment_policy": "Unjudged items have zero metric gain; they are not automatically training negatives. Original qrels denominators are preserved.",
    }
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "rankings.jsonl", run_rows)
    write_jsonl(output / "per_query.jsonl", per_query)
    write_json(output / "summary.json", summary)
    write_json(output / "queries.json", queries)
    return summary


def compare_runs(baseline: Path, candidate: Path, output: Path) -> dict:
    from searchdata.storage import read_jsonl

    a = json.loads((baseline / "summary.json").read_text(encoding="utf-8"))
    b = json.loads((candidate / "summary.json").read_text(encoding="utf-8"))
    if a["split"] != b["split"] or a["dataset_path"] != b["dataset_path"]:
        raise ValueError("Comparison requires the same dataset and split")
    if (baseline / "queries.json").read_bytes() != (candidate / "queries.json").read_bytes():
        raise ValueError("Query sets differ")
    left = list(read_jsonl(baseline / "per_query.jsonl"))
    right = list(read_jsonl(candidate / "per_query.jsonl"))
    result = {
        "baseline": str(baseline),
        "candidate": str(candidate),
        "comparisons": [
            paired_bootstrap(left, right, field) for field in ("ndcg@10", "recall@100")
        ],
        "interpretation": "Paired query bootstrap for the measured configurations; no online or causal generalization is implied.",
    }
    write_json(output, result)
    return result
