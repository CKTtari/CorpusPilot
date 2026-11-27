"""Measure the marginal retrieval value of retaining the source body."""
from __future__ import annotations

import json
from pathlib import Path

from searchdata.datasets import load_documents
from searchdata.embeddings import EncoderSpec, LocalEncoder, document_text
from searchdata.metrics import paired_bootstrap
from searchdata.model_experiment import retrieval_comparison
from searchdata.storage import preserve_existing, read_jsonl, write_json


def evaluate_content_value(
    corpus: Path, dataset: Path, reference: Path, model_path: Path, output: Path,
) -> dict:
    documents = load_documents(corpus)
    full = json.loads((reference / "retrieval_summary.json").read_text(encoding="utf-8"))
    identifiers = json.loads((reference / "document_ids.json").read_text(encoding="utf-8"))
    if identifiers != [row["doc_id"] for row in documents] or full["documents"] != len(documents):
        raise ValueError("Reference evaluation does not match corpus")
    spec = EncoderSpec("sentence-transformers/all-MiniLM-L6-v2", model_path.name, device="cpu")
    reference_spec = json.loads((reference / "summary.json").read_text(encoding="utf-8"))["encoder"]
    if reference_spec != spec.__dict__:
        raise ValueError("Reference model/preprocessing differs")
    preserve_existing(output)
    output.mkdir(parents=True)
    encoder = LocalEncoder(str(model_path.resolve()), spec)
    titles = [{**row, "text": ""} for row in documents]
    texts = [document_text(row) for row in titles]
    lengths = encoder.token_lengths(texts)
    vectors, cost = encoder.encode_layout(texts, lengths, 32, "library")
    title_result = retrieval_comparison(titles, vectors, encoder, dataset, output / "title_only")
    comparisons = {}
    for method in ("bm25", "dense", "hybrid_rrf"):
        title_rows = list(read_jsonl(output / "title_only" / f"{method}_per_query.jsonl"))
        full_rows = list(read_jsonl(reference / f"{method}_per_query.jsonl"))
        comparisons[method] = {
            "title_only": title_result["metrics"][method],
            "title_and_body": full["metrics"][method],
            "body_value_ndcg": paired_bootstrap(title_rows, full_rows, "ndcg@10"),
            "body_value_recall": paired_bootstrap(title_rows, full_rows, "recall@100"),
        }
    result = {
        "intervention": "Remove body text only; retain all document IDs, original qrels, encoder and ranking parameters",
        "scope": "Offline field ablation on SciFact scientific abstracts; not a measurement of HTML extractor quality or technical-document user satisfaction",
        "title_only_encoding": cost,
        "comparisons": comparisons,
        "source_characters": {
            "title_only": sum(len(row["title"]) for row in documents),
            "title_and_body": sum(len(document_text(row)) for row in documents),
        },
        "selection_or_test_tuning": False,
    }
    write_json(output / "summary.json", result)
    return result
