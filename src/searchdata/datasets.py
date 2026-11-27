from __future__ import annotations

import csv
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import httpx

from searchdata.storage import preserve_existing, read_jsonl, utc_now, write_json

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
SUPPORTED_DATASETS = {"scifact"}


def download_beir(name: str, root: Path) -> Path:
    """Download the upstream release; never construct labels from search output."""
    if name not in SUPPORTED_DATASETS:
        raise ValueError(f"Supported initial datasets: {sorted(SUPPORTED_DATASETS)}")
    target = root / "benchmarks" / name
    required = ["corpus.jsonl", "queries.jsonl", "qrels/test.tsv"]
    if all((target / member).is_file() for member in required):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.parent / "no-use"
    staging.mkdir(exist_ok=True)
    temporary_path = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=staging))
    archive = temporary_path / f"{name}.zip"
    with httpx.stream(
        "GET", BEIR_URL.format(name=name), follow_redirects=True, timeout=90
    ) as response:
        response.raise_for_status()
        with archive.open("wb") as stream:
            for block in response.iter_bytes():
                stream.write(block)
    with zipfile.ZipFile(archive) as compressed:
        for member in compressed.infolist():
            resolved = (temporary_path / member.filename).resolve()
            if not resolved.is_relative_to(temporary_path.resolve()):
                raise ValueError("Dataset archive contains an unsafe path")
        compressed.extractall(temporary_path)
    unpacked = temporary_path / name
    if not all((unpacked / member).is_file() for member in required):
        raise ValueError("Dataset release is missing required files")
    preserve_existing(target)
    shutil.copytree(unpacked, target)
    write_json(
        target / "source.json",
        {
            "name": name,
            "source_url": BEIR_URL.format(name=name),
            "downloaded_at": utc_now(),
            "usage": "Upstream retrieval benchmark; preserve document and query IDs.",
            "upstream": "https://github.com/beir-cellar/beir",
        },
    )
    return target


def load_queries(dataset: Path, split: str) -> tuple[dict[str, str], dict[str, dict[str, int]]]:
    qrels: dict[str, dict[str, int]] = {}
    with (dataset / "qrels" / f"{split}.tsv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            query_id, document_id = str(row["query-id"]), str(row["corpus-id"])
            grade = int(row["score"])
            previous = qrels.setdefault(query_id, {}).get(document_id)
            if previous is not None and previous != grade:
                raise ValueError(f"Conflicting relevance grades: {query_id}/{document_id}")
            qrels[query_id][document_id] = grade
    all_queries = {
        str(row["_id"]): str(row["text"]) for row in read_jsonl(dataset / "queries.jsonl")
    }
    missing = qrels.keys() - all_queries.keys()
    if missing:
        raise ValueError(f"Qrels reference missing queries: {sorted(missing)[:5]}")
    return {key: all_queries[key] for key in sorted(qrels)}, qrels


def load_documents(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        documents = []
        for row in read_jsonl(path):
            documents.append(
                {
                    "doc_id": str(row.get("doc_id", row.get("_id", ""))),
                    "title": str(row.get("title") or ""),
                    "text": str(row.get("text") or ""),
                }
            )
    else:
        import pyarrow.dataset as ds

        documents = (
            ds.dataset(path, format="parquet", exclude_invalid_files=True)
            .to_table(columns=["doc_id", "title", "text"])
            .to_pylist()
        )
    identifiers = [row["doc_id"] for row in documents]
    if not all(identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError("Corpus must have unique, nonempty document IDs")
    if not documents:
        raise ValueError("Corpus is empty")
    return sorted(documents, key=lambda row: row["doc_id"])


def read_source(dataset: Path) -> dict:
    path = dataset / "source.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
