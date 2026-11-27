"""Effect-first technical retrieval evaluation and fixed-candidate reranking."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from searchdata.datasets import load_documents, load_queries, read_source
from searchdata.diagnostics import support_inventory
from searchdata.experiments import run_bm25
from searchdata.freshstack import load_nuggets, nugget_metrics
from searchdata.metrics import evaluate, paired_bootstrap
from searchdata.storage import read_jsonl, utc_now, write_json, write_jsonl


def evaluate_technical(dataset: Path, output: Path, model_path: Path | None = None,
                       rerank_depth: int = 20, max_length: int = 384,
                       baseline_path: Path | None = None,
                       context_policy: str = "truncate", tokenizer_mode: str = "plain") -> dict:
    if rerank_depth < 10 or rerank_depth > 100:
        raise ValueError("Rerank depth must be between 10 and 100")
    if context_policy not in {"truncate", "prefix_window", "lexical_window"}:
        raise ValueError("Unknown context policy")
    if baseline_path and tokenizer_mode != "plain":
        raise ValueError("A shared baseline cannot be relabeled with a different tokenizer")
    corpus = dataset / "corpus.jsonl"
    baseline_dir = baseline_path or output / "bm25"
    if not (baseline_dir / "summary.json").exists():
        print("Building BM25 over the entire upstream corpus", flush=True)
        run_bm25(dataset, corpus, baseline_dir, tokenizer_mode=tokenizer_mode)
    queries, qrels = load_queries(dataset, "test")
    if json.loads((baseline_dir / "queries.json").read_text(encoding="utf-8")) != queries:
        raise ValueError("Saved baseline queries differ")
    baseline_summary = json.loads((baseline_dir / "summary.json").read_text(encoding="utf-8"))
    if baseline_summary["source"] != read_source(dataset):
        raise ValueError("Saved baseline belongs to a different dataset revision")
    nuggets = load_nuggets(dataset)
    rankings = {r["query_id"]: [h["doc_id"] for h in r["hits"]]
                for r in read_jsonl(baseline_dir / "rankings.jsonl")}
    coverage, coverage_rows = nugget_metrics(nuggets, rankings)
    baseline_rows = list(read_jsonl(baseline_dir / "per_query.jsonl"))
    # Shared baseline directories are read-only when several models are compared.
    coverage_output = output / "baseline_coverage.jsonl" if baseline_path else baseline_dir / "coverage_per_query.jsonl"
    write_jsonl(coverage_output, coverage_rows)
    summary = {"created_at": utc_now(), "dataset_source": read_source(dataset),
               "primary_metrics": ["nugget_coverage@10", "support_hit@10", "complete_coverage@10"],
               "baseline": {"retrieval": baseline_summary["metrics"], "support": coverage},
               "lexical_parameters": baseline_summary["parameters"],
               "metric_scope": "Upstream nugget support, not version-aware labels, human answer accuracy or online success. Standard NDCG is local exponential-gain NDCG, not official alpha-NDCG.",
               "split_policy": "Official test, no fitting or parameter search", "comparisons": {}}
    if context_policy != "truncate":
        summary["method_development"] = ("Window policy fixed after diagnosing initial LangChain test truncation. "
                                         "LangChain is exploratory; Godot is a separate transfer check. No test labels enter window selection.")
    write_json(output / "summary.json", summary)
    if model_path is None:
        return summary

    from searchdata.model_validation import validate_cross_encoder_checkpoint

    validate_cross_encoder_checkpoint(model_path)
    import torch
    from sentence_transformers import CrossEncoder

    torch.set_num_threads(4)
    model = CrossEncoder(str(model_path.resolve()), max_length=max_length, device="cpu",
                         local_files_only=True)
    docs = {doc["doc_id"]: doc for doc in load_documents(corpus)}
    inventory, inventory_rows = support_inventory(nuggets, rankings, set(docs))
    summary["baseline_failure_inventory"] = inventory
    write_jsonl(output / "baseline_support_inventory.jsonl", inventory_rows)
    reranked, rows = {}, []
    long_inputs = 0
    windows_stats = {"available_windows": 0, "non_prefix_windows": 0, "shortened_queries": 0}
    for number, (qid, query) in enumerate(queries.items(), 1):
        candidates = rankings[qid][:rerank_depth]
        pairs = [(query, docs[did]["title"] + "\n" + docs[did]["text"]) for did in candidates]
        for pair in pairs:
            encoded = model.tokenizer(*pair, truncation=False, verbose=False)
            long_inputs += len(encoded["input_ids"]) > max_length
        if context_policy in {"prefix_window", "lexical_window"}:
            from searchdata.context_selection import choose_window

            selected_pairs = []
            for query_text, document in pairs:
                pair, stats = choose_window(query_text, document, model.tokenizer, max_length,
                                            select_relevant=context_policy == "lexical_window")
                selected_pairs.append(pair)
                windows_stats["available_windows"] += stats["available_windows"]
                windows_stats["non_prefix_windows"] += stats["non_prefix_window"]
                windows_stats["shortened_queries"] += stats["query_was_shortened"]
            pairs = selected_pairs
        scores = np.asarray(model.predict(pairs, batch_size=4, show_progress_bar=False)).reshape(-1)
        prefix = [did for _, did in sorted(zip(scores, candidates, strict=True), key=lambda item: (-float(item[0]), item[1]))]
        reranked[qid] = prefix + rankings[qid][rerank_depth:]
        rows.append({"query_id": qid, "hits": [{"doc_id": did} for did in reranked[qid]]})
        if number % 10 == 0:
            print(f"Reranked {number}/{len(queries)} queries", flush=True)
    aggregate, candidate_rows = evaluate(qrels, reranked)
    support, support_rows = nugget_metrics(nuggets, reranked)
    comparisons = {field: paired_bootstrap(coverage_rows, support_rows, field)
                   for field in summary["primary_metrics"]}
    comparisons["ndcg@10"] = paired_bootstrap(baseline_rows, candidate_rows, "ndcg@10")
    model_source = json.loads((model_path / "source.json").read_text(encoding="utf-8"))
    summary.update(reranker={"path": str(model_path), "source": model_source,
                            "rerank_depth": rerank_depth, "max_length": max_length,
                            "trained_here": "training_pairs" in model_source,
                            "context_policy": context_policy, "context_selection": windows_stats,
                            "inference_batch_size": 4,
                            "truncated_pairs": long_inputs, "input_pairs": sum(min(rerank_depth, len(v)) for v in rankings.values())},
                   candidate={"retrieval": aggregate, "support": support}, comparisons=comparisons)
    by_base = {r["query_id"]: r for r in coverage_rows}
    cases = []
    for row in support_rows:
        qid = row["query_id"]
        delta = row["nugget_coverage@10"] - by_base[qid]["nugget_coverage@10"]
        cases.append({"query_id": qid, "query": queries[qid], "coverage_delta": delta,
                      "before": by_base[qid], "after": row,
                      "baseline_top10": rankings[qid][:10], "candidate_top10": reranked[qid][:10]})
    write_jsonl(output / "reranked/rankings.jsonl", rows)
    write_jsonl(output / "reranked/per_query.jsonl", candidate_rows)
    write_jsonl(output / "reranked/coverage_per_query.jsonl", support_rows)
    write_jsonl(output / "failure_analysis.jsonl", sorted(cases, key=lambda x: (x["coverage_delta"], x["query_id"])))
    write_json(output / "summary.json", summary)
    return summary
