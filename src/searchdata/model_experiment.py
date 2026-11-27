from __future__ import annotations

import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from searchdata.datasets import load_documents, load_queries
from searchdata.embeddings import (
    EmbeddingCache,
    EncoderSpec,
    LocalEncoder,
    cached_encode,
    document_text,
    encode_ray,
)
from searchdata.metrics import evaluate, paired_bootstrap
from searchdata.retrieval import BM25Index
from searchdata.storage import preserve_existing, write_json, write_jsonl


def repeat_cache_experiment(
    corpus: Path, updated_corpus: Path, reference: Path, output: Path,
    model_path: Path, repeats: int = 2,
) -> dict:
    """Independent cache namespaces per repeat, with alternating timing order."""
    if repeats < 1:
        raise ValueError("At least one additional repeat is required")
    documents, updated = load_documents(corpus), load_documents(updated_corpus)
    identifiers = json.loads((reference / "document_ids.json").read_text(encoding="utf-8"))
    if identifiers != [row["doc_id"] for row in documents]:
        raise ValueError("Reference vectors do not match corpus document order")
    vectors = np.load(reference / "document_vectors.npy")
    spec = EncoderSpec("sentence-transformers/all-MiniLM-L6-v2", model_path.name, device="cpu")
    reference_spec = json.loads((reference / "summary.json").read_text(encoding="utf-8"))["encoder"]
    if reference_spec != spec.__dict__:
        raise ValueError("Reference vectors use another model or preprocessing configuration")
    encoder = LocalEncoder(str(model_path.resolve()), spec)
    texts = [document_text(row) for row in updated]
    expected_missing = len(
        {spec.key(text) for text in texts}
        - {spec.key(document_text(row)) for row in documents}
    )
    preserve_existing(output)
    output.mkdir(parents=True)
    measurements = []
    for iteration in range(repeats):
        cache = EmbeddingCache(output / f"repeat-{iteration + 1}.sqlite")
        try:
            cache.put_many([
                (spec.key(document_text(row)), vector)
                for row, vector in zip(documents, vectors, strict=True)
            ])

            def full_encode():
                started = time.perf_counter()
                result = encoder.encode(texts, 32)
                return result, time.perf_counter() - started

            if iteration % 2 == 0:
                full, full_seconds = full_encode()
                incremental, stats = cached_encode(texts, encoder, cache, 32)
            else:
                incremental, stats = cached_encode(texts, encoder, cache, 32)
                full, full_seconds = full_encode()
            error = float(np.max(np.abs(full - incremental)))
            if error > 2e-5 or stats["computed_rows"] != expected_missing:
                raise AssertionError(f"Controlled workload changed: {error}, {stats}")
            measurement = {"iteration": iteration + 1, "full_seconds": full_seconds,
                           "incremental": stats, "maximum_absolute_error": error,
                           "speedup": full_seconds / stats["seconds"]}
            measurements.append(measurement)
            write_json(output / "progress.json", measurements)
            print(f"Repeat {iteration + 1}: full={full_seconds:.3f}s incremental={stats['seconds']:.3f}s", flush=True)
        finally:
            cache.close()
    summary = {"additional_repeats": measurements, "initial_measurement": "../cache_result.json",
               "scope": "CPU float32, warm encoder, independent caches primed with original corpus vectors; initialization and cache priming excluded."}
    write_json(output / "summary.json", summary)
    return summary


def retrieval_comparison(
    documents: list[dict], vectors: np.ndarray, encoder: LocalEncoder, dataset: Path, output: Path
) -> dict:
    queries, qrels = load_queries(dataset, "test")
    query_ids = list(queries)
    started = time.perf_counter()
    query_vectors = encoder.encode(list(queries.values()))
    query_encoding_seconds = time.perf_counter() - started
    identifiers = np.array([row["doc_id"] for row in documents])
    lexical = BM25Index(documents)
    rankings = {method: {} for method in ("bm25", "dense", "hybrid_rrf")}
    for position, query_id in enumerate(query_ids):
        sparse_hits = lexical.search(queries[query_id], 100)
        sparse = [hit["doc_id"] for hit in sparse_hits]
        scores = vectors @ query_vectors[position]
        dense = identifiers[np.lexsort((identifiers, -scores))[:100]].tolist()
        fusion: dict[str, float] = {}
        for result in (sparse, dense):
            for rank, doc_id in enumerate(result, 1):
                fusion[doc_id] = fusion.get(doc_id, 0) + 1 / (60 + rank)
        hybrid = sorted(fusion, key=lambda doc_id: (-fusion[doc_id], doc_id))[:100]
        for method, result in (("bm25", sparse), ("dense", dense), ("hybrid_rrf", hybrid)):
            rankings[method][query_id] = result
    aggregate, per_query = {}, {}
    for method in rankings:
        aggregate[method], per_query[method] = evaluate(qrels, rankings[method])
        write_jsonl(output / f"{method}_per_query.jsonl", per_query[method])
        write_jsonl(
            output / f"{method}_rankings.jsonl",
            [{"query_id": qid, "doc_ids": docs} for qid, docs in rankings[method].items()],
        )
    summary = {
        "split": "test",
        "queries": len(queries),
        "documents": len(documents),
        "metrics": aggregate,
        "query_batch_encoding_seconds": query_encoding_seconds,
        "hybrid_vs_bm25": paired_bootstrap(per_query["bm25"], per_query["hybrid_rrf"], "ndcg@10"),
        "dense_vs_bm25": paired_bootstrap(per_query["bm25"], per_query["dense"], "ndcg@10"),
        "predeclared_parameters": {
            "rrf_rank_constant": 60,
            "candidates_per_retriever": 100,
            "weights": "equal",
            "test_tuning": False,
        },
        "scope": "Offline retrieval over the unchanged benchmark corpus; controlled update documents are not evaluated using stale benchmark judgments.",
    }
    write_json(output / "retrieval_summary.json", summary)
    return summary


def run_model_experiment(
    corpus: Path,
    updated_corpus: Path,
    dataset: Path,
    output: Path,
    model_path: Path,
    device: str = "cpu",
    batch_size: int = 32,
    layout_rows: int = 512,
    repeats: int = 3,
    run_ray: bool = False,
) -> dict:
    documents, updated = load_documents(corpus), load_documents(updated_corpus)
    texts, updated_texts = (
        [document_text(row) for row in documents],
        [document_text(row) for row in updated],
    )
    preserve_existing(output)
    output.mkdir(parents=True, exist_ok=True)
    spec = EncoderSpec("sentence-transformers/all-MiniLM-L6-v2", model_path.name, device=device)
    encoder = LocalEncoder(str(model_path.resolve()), spec)
    started = time.perf_counter()
    lengths = encoder.token_lengths(texts)
    length_analysis_seconds = time.perf_counter() - started
    full_vectors, full_stats = encoder.encode_layout(texts, lengths, batch_size, "library")
    np.save(output / "document_vectors.npy", full_vectors)
    write_json(output / "document_ids.json", [row["doc_id"] for row in documents])
    cache = EmbeddingCache(output / "embeddings.sqlite")
    try:
        cache.put_many(
            [(spec.key(text), vector) for text, vector in zip(texts, full_vectors, strict=True)]
        )
        incremental_vectors, incremental_stats = cached_encode(
            updated_texts, encoder, cache, batch_size
        )
        encoder.synchronize()
        started = time.perf_counter()
        updated_full_vectors = encoder.encode(updated_texts, batch_size)
        encoder.synchronize()
        updated_full_seconds = time.perf_counter() - started
        maximum_error = float(np.max(np.abs(incremental_vectors - updated_full_vectors)))
        if maximum_error > 2e-5:
            raise AssertionError(f"Cached embeddings differ from recomputation: {maximum_error}")
        replay_vectors, replay_stats = cached_encode(updated_texts, encoder, cache, batch_size)
        if not np.array_equal(replay_vectors, incremental_vectors):
            raise AssertionError("Cache-only replay changed vectors")
    finally:
        cache.close()
    write_json(
        output / "cache_result.json",
        {
            "full_updated_seconds": updated_full_seconds,
            "incremental": incremental_stats,
            "replay": replay_stats,
            "maximum_absolute_error": maximum_error,
            "measured_speedup": updated_full_seconds / incremental_stats["seconds"],
            "avoided_model_rows_fraction": 1
            - incremental_stats["computed_rows"] / len(updated_texts),
        },
    )
    print(
        f"Embedding cache: {incremental_stats['computed_rows']}/{len(updated_texts)} model rows, max error {maximum_error:.3g}",
        flush=True,
    )
    selected_texts, selected_lengths = texts[:layout_rows], lengths[:layout_rows]
    layouts = {}
    for layout in ("library", "arrival", "token_length"):
        measurements = []
        for _ in range(repeats):
            values, stats = encoder.encode_layout(
                selected_texts, selected_lengths, batch_size, layout
            )
            error = float(np.max(np.abs(values - full_vectors[: len(selected_texts)])))
            if error > 2e-5:
                raise AssertionError(f"Batch scheduling changed embeddings: {error}")
            stats["maximum_absolute_error"] = error
            measurements.append(stats)
        layouts[layout] = {
            "runs": measurements,
            "median_seconds": statistics.median(row["seconds"] for row in measurements),
        }
    write_json(output / "batch_layouts.json", layouts)
    retrieval = retrieval_comparison(documents, full_vectors, encoder, dataset, output)
    ray_result = None
    if run_ray:
        values, ray_result = encode_ray(
            texts,
            lengths,
            str(model_path.resolve()),
            spec,
            batch_size,
            "token_length",
            output / "ray-temp",
        )
        ray_result["maximum_absolute_error"] = float(np.max(np.abs(values - full_vectors)))
        if ray_result["maximum_absolute_error"] > 2e-5:
            raise AssertionError("Ray and local model outputs differ")
    summary = {
        "encoder": spec.__dict__,
        "model_load_seconds": encoder.load_seconds,
        "length_analysis_seconds": length_analysis_seconds,
        "full_initial_encoding": full_stats,
        "cache": {
            "full_updated_seconds": updated_full_seconds,
            "incremental": incremental_stats,
            "replay": replay_stats,
            "maximum_absolute_error": maximum_error,
            "measured_speedup": updated_full_seconds / incremental_stats["seconds"],
            "avoided_model_rows_fraction": 1
            - incremental_stats["computed_rows"] / len(updated_texts),
        },
        "batch_layouts": layouts,
        "retrieval": retrieval,
        "ray": ray_result,
        "hardware": {
            "python": platform.python_version(),
            "torch": encoder.torch.__version__,
            "device": device,
            "gpu": encoder.torch.cuda.get_device_name()
            if encoder.torch.cuda.is_available()
            else None,
            "cpu_model_threads": encoder.torch.get_num_threads(),
        },
        "limitations": [
            "Single-machine experiment",
            "Controlled source updates, not online user activity",
            "Warm model cache timings exclude process/model initialization",
        ],
    }
    write_json(output / "summary.json", summary)
    return summary
