"""Pinned FreshStack inputs, retaining nugget judgments and the official test split."""
from __future__ import annotations

import csv
from pathlib import Path

import pyarrow.parquet as pq

from searchdata.artifacts import fetch_artifact
from searchdata.storage import read_jsonl, utc_now, write_json, write_jsonl

QUERY_REVISION = "023ac3a14caf9d6ebb13d01adcfb8fa05e5a9630"
CORPUS_REVISION = "069f66dc323e163b48b10d08408d282733d4393b"
SIZES = {"langchain": (70_930_374, 661_304), "godot": (33_422_376, 291_414)}


def convert_freshstack(corpus_path: Path, queries_path: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    by_id = {}
    raw_rows, conflicting_duplicates = 0, 0
    for batch in pq.ParquetFile(corpus_path).iter_batches(batch_size=1024):
        for row in batch.to_pylist():
            raw_rows += 1
            doc = {"_id": str(row["_id"]), "title": row.get("title") or "", "text": row["text"]}
            if doc["_id"] in by_id and by_id[doc["_id"]] != doc:
                conflicting_duplicates += 1
            # Match upstream DataLoader's dictionary construction, including last-row wins.
            by_id[doc["_id"]] = doc
    documents = list(by_id.values())
    identifiers = {row["_id"] for row in documents}
    if len(identifiers) != len(documents) or "" in identifiers:
        raise ValueError("FreshStack document identifiers are not unique")
    queries, nuggets, qrels = [], [], {}
    for batch in pq.ParquetFile(queries_path).iter_batches():
        for row in batch.to_pylist():
            qid = str(row["query_id"])
            queries.append({"_id": qid, "text": ((row.get("query_title") or "") + " " +
                                                 (row.get("query_text") or "")).strip()})
            if qid in qrels:
                raise ValueError(f"Duplicate query: {qid}")
            qrels[qid] = {}
            for nugget in row["nuggets"]:
                relevant = sorted(set(map(str, nugget["relevant_corpus_ids"])))
                negative = sorted(set(map(str, nugget["non_relevant_corpus_ids"])))
                if set(relevant) & set(negative):
                    raise ValueError("Contradictory nugget judgments")
                missing = (set(relevant) | set(negative)) - identifiers
                if missing:
                    raise ValueError(f"Judgments reference absent documents: {sorted(missing)[:3]}")
                nuggets.append({"query_id": qid, "nugget_id": str(nugget["_id"]),
                                "text": nugget["text"], "relevant_ids": relevant,
                                "non_relevant_ids": negative})
                for doc in negative:
                    qrels[qid].setdefault(doc, 0)
                for doc in relevant:
                    qrels[qid][doc] = qrels[qid].get(doc, 0) + 1
    write_jsonl(output / "corpus.jsonl", documents)
    write_jsonl(output / "queries.jsonl", queries)
    write_jsonl(output / "nuggets.jsonl", nuggets)
    (output / "qrels").mkdir(exist_ok=True)
    from searchdata.storage import preserve_existing
    path = output / "qrels/test.tsv"
    preserve_existing(path)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["query-id", "corpus-id", "score"])
        for qid in sorted(qrels):
            writer.writerows((qid, did, grade) for did, grade in sorted(qrels[qid].items()))
    return {"documents": len(documents), "upstream_rows": raw_rows,
            "repeated_id_rows": raw_rows - len(documents),
            "conflicting_duplicate_rows": conflicting_duplicates,
            "duplicate_id_policy": "Last row wins, matching upstream DataLoader; original parquet retained.",
            "queries": len(queries), "nuggets": len(nuggets),
            "unrecoverable_nuggets": sum(not n["relevant_ids"] for n in nuggets),
            "positive_query_document_pairs": sum(g > 0 for ds in qrels.values() for g in ds.values())}


def download_freshstack(root: Path, topic: str = "langchain") -> Path:
    if topic not in SIZES:
        raise ValueError(f"Supported topics: {sorted(SIZES)}")
    target = root / "benchmarks" / f"freshstack-{topic}"
    if (target / "source.json").exists():
        required = ["corpus.jsonl", "queries.jsonl", "nuggets.jsonl", "qrels/test.tsv"]
        if all((target / member).exists() for member in required):
            return target
    corpus_bytes, query_bytes = SIZES[topic]
    inputs = []
    for repo, revision, split, size in [
        ("corpus", CORPUS_REVISION, "train", corpus_bytes),
        ("queries", QUERY_REVISION, "test", query_bytes),
    ]:
        url = (f"https://huggingface.co/datasets/freshstack/{repo}-oct-2024/resolve/"
               f"{revision}/{topic}/{split}-00000-of-00001.parquet")
        inputs.append(fetch_artifact(url, target / "upstream" / f"{repo}.parquet", size))
    counts = convert_freshstack(target / "upstream/corpus.parquet",
                               target / "upstream/queries.parquet", target)
    write_json(target / "source.json", {"name": f"freshstack-{topic}", "created_at": utc_now(),
               "corpus_revision": CORPUS_REVISION, "query_revision": QUERY_REVISION,
               "inputs": inputs, **counts, "license": "CC-BY-SA-4.0; upstream attribution required",
               "split_policy": "Official test only. Not permitted for training or selection.",
               "label_policy": "Upstream nugget judgments; not new manual annotations by this project.",
               "metric_policy": "Query grades sum nugget support; standard local NDCG uses exponential gains. Official alpha-NDCG is not computed by this adapter."})
    return target


def nugget_metrics(nuggets: list[dict], rankings: dict[str, list[str]],
                   cutoffs: tuple[int, ...] = (5, 10, 100)) -> tuple[dict, list[dict]]:
    if not cutoffs or any(k < 1 for k in cutoffs):
        raise ValueError("Cutoffs must be positive")
    grouped: dict[str, list[dict]] = {}
    seen = set()
    for nugget in nuggets:
        identity = (nugget["query_id"], nugget["nugget_id"])
        if identity in seen:
            raise ValueError("Duplicate nugget")
        seen.add(identity)
        grouped.setdefault(nugget["query_id"], []).append(nugget)
    rows = []
    for qid, required in sorted(grouped.items()):
        ranking = rankings.get(qid, [])
        if len(ranking) != len(set(ranking)):
            raise ValueError("Duplicate ranked document")
        row = {"query_id": qid, "nuggets": len(required)}
        for k in cutoffs:
            selected = set(ranking[:k])
            covered = sum(bool(selected.intersection(n["relevant_ids"])) for n in required)
            row[f"nugget_coverage@{k}"] = covered / len(required)
            row[f"support_hit@{k}"] = float(covered > 0)
            row[f"complete_coverage@{k}"] = float(covered == len(required))
        rows.append(row)
    if not rows:
        raise ValueError("No nuggets")
    metrics = {key: sum(row[key] for row in rows) / len(rows)
               for key in rows[0] if "@" in key}
    metrics["evaluated_queries"] = len(rows)
    return metrics, rows


def load_nuggets(dataset: Path) -> list[dict]:
    return list(read_jsonl(dataset / "nuggets.jsonl"))
