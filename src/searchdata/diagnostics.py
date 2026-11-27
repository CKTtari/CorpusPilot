"""Offline failure attribution from judgments; never imported by search policies."""
from __future__ import annotations


def support_inventory(nuggets: list[dict], rankings: dict[str, list[str]],
                       corpus_ids: set[str]) -> tuple[dict, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for nugget in nuggets:
        grouped.setdefault(nugget["query_id"], []).append(nugget)
    counts = {"questions": len(grouped), "no_support_in_corpus": 0,
              "support_in_corpus_but_none_in_top100": 0,
              "support_in_top100_but_none_in_top10": 0,
              "some_support_top10_but_incomplete": 0, "complete_top10": 0}
    rows = []
    for qid, required in sorted(grouped.items()):
        ranks = {did: index + 1 for index, did in enumerate(rankings.get(qid, []))}
        records = []
        for n in required:
            relevant = set(n["relevant_ids"])
            present = bool(relevant & corpus_ids)
            rank = min((ranks[did] for did in relevant if did in ranks), default=None)
            records.append({"nugget_id": n["nugget_id"], "text": n["text"],
                            "support_in_corpus": present, "best_support_rank": rank})
        in_corpus = any(n["support_in_corpus"] for n in records)
        top100 = any(n["best_support_rank"] is not None and n["best_support_rank"] <= 100 for n in records)
        top10 = sum(n["best_support_rank"] is not None and n["best_support_rank"] <= 10 for n in records)
        if not in_corpus:
            category = "no_support_in_corpus"
        elif not top100:
            category = "support_in_corpus_but_none_in_top100"
        elif not top10:
            category = "support_in_top100_but_none_in_top10"
        elif top10 < len(required):
            category = "some_support_top10_but_incomplete"
        else:
            category = "complete_top10"
        counts[category] += 1
        rows.append({"query_id": qid, "category": category, "nuggets": records})
    counts["scope"] = "Gold-assisted offline inventory; categories are not predictions or proven generation failure causes. Corpus support is not model-accessible sufficiency."
    return counts, rows
