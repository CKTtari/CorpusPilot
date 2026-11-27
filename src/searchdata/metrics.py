from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np


def evaluate(
    qrels: Mapping[str, Mapping[str, int]],
    rankings: Mapping[str, Sequence[str]],
    cutoffs: Sequence[int] = (10, 100),
) -> tuple[dict[str, float], list[dict]]:
    """Macro metrics over every positively judged query, including empty results.

    NDCG uses exponential gains. Unjudged documents have zero metric gain, as in
    standard pooled evaluation; this is NOT a label for training negative samples.
    Recall denominators always use the original qrels, including removed documents.
    """
    if not cutoffs or any(k <= 0 for k in cutoffs):
        raise ValueError("Metric cutoffs must be positive")
    per_query = []
    for query_id in sorted(qrels):
        judgments = qrels[query_id]
        positive = {doc_id for doc_id, grade in judgments.items() if grade > 0}
        if not positive:
            continue
        ranked = list(rankings.get(query_id, ()))
        if len(ranked) != len(set(ranked)):
            raise ValueError(f"Duplicate document in ranking for {query_id}")
        row: dict = {"query_id": query_id, "relevant_documents": len(positive)}
        for k in sorted(set(cutoffs)):
            selected = ranked[:k]
            grades = [max(0, judgments.get(doc_id, 0)) for doc_id in selected]
            ideal = sorted((max(0, x) for x in judgments.values()), reverse=True)[:k]
            dcg = sum((2**grade - 1) / math.log2(rank + 2) for rank, grade in enumerate(grades))
            idcg = sum((2**grade - 1) / math.log2(rank + 2) for rank, grade in enumerate(ideal))
            hits = sum(doc_id in positive for doc_id in selected)
            row[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
            row[f"recall@{k}"] = hits / len(positive)
            row[f"precision@{k}"] = hits / k
            row[f"mrr@{k}"] = next(
                (1 / rank for rank, doc_id in enumerate(selected, 1) if doc_id in positive), 0.0
            )
            row[f"judged_fraction@{k}"] = sum(doc_id in judgments for doc_id in selected) / k
        per_query.append(row)
    if not per_query:
        raise ValueError("No positively judged queries are available")
    fields = [field for field in per_query[0] if field not in {"query_id", "relevant_documents"}]
    aggregate = {field: float(np.mean([row[field] for row in per_query])) for field in fields}
    aggregate["evaluated_queries"] = len(per_query)
    aggregate["queries_without_positive_judgments"] = len(qrels) - len(per_query)
    return aggregate, per_query


def paired_bootstrap(
    baseline: Sequence[dict],
    candidate: Sequence[dict],
    metric: str,
    samples: int = 2000,
    seed: int = 42,
) -> dict:
    left = {row["query_id"]: row[metric] for row in baseline}
    right = {row["query_id"]: row[metric] for row in candidate}
    if left.keys() != right.keys() or not left:
        raise ValueError("Paired comparison requires the same nonempty set of queries")
    if samples < 1:
        raise ValueError("Bootstrap samples must be positive")
    differences = np.array([right[key] - left[key] for key in sorted(left)], dtype=float)
    rng = np.random.default_rng(seed)
    bootstrap = np.array(
        [
            differences[rng.integers(0, len(differences), size=len(differences))].mean()
            for _ in range(samples)
        ]
    )
    return {
        "metric": metric,
        "mean_delta": float(differences.mean()),
        "ci95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "paired_queries": len(left),
        "bootstrap_samples": samples,
        "seed": seed,
        "improved_queries": int((differences > 0).sum()),
        "worsened_queries": int((differences < 0).sum()),
        "unchanged_queries": int((differences == 0).sum()),
    }
