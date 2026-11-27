"""Versioned data-asset contracts for collection, curation, and training.

The manifest is deliberately independent of Spark so that a small local run and
the Spark path publish the same lineage record. It validates the asset boundary
and reports missing provenance without pretending that a metadata score proves
semantic correctness.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from searchdata.storage import read_jsonl, utc_now, write_json

MANIFEST_VERSION = "asset-manifest-v1"

STAGE_FIELDS: dict[str, tuple[str, ...]] = {
    "raw": ("doc_id", "source_url", "fetched_at"),
    "normalized": ("doc_id", "title", "text", "content_hash"),
    "chunk": ("doc_id", "parent_doc_id", "text", "parser_version"),
    "training": ("task_id",),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _nonempty(record: dict, field: str) -> bool:
    value = record.get(field)
    return value is not None and str(value).strip() != ""


def _schema(rows: Iterable[dict]) -> list[str]:
    fields: set[str] = set()
    for row in rows:
        fields.update(row)
    return sorted(fields)


def inspect_jsonl(path: Path, stage: str) -> dict:
    """Inspect one JSONL asset and return a deterministic, serializable report."""
    path = path.resolve()
    if stage not in STAGE_FIELDS:
        raise ValueError(f"Unsupported asset stage: {stage}")
    if not path.is_file():
        raise FileNotFoundError(path)

    rows = list(read_jsonl(path))
    required = STAGE_FIELDS[stage]
    identity = "task_id" if stage == "training" else "doc_id"
    duplicate_ids = [key for key, count in Counter(row.get(identity) for row in rows).items()
                     if key in (None, "") or count > 1]
    missing_required = sum(
        1 for row in rows if any(not _nonempty(row, field) for field in required)
    )
    provenance_fields = ("source_url", "raw_sha256", "source_version", "license")
    provenance_complete = sum(
        1 for row in rows if all(_nonempty(row, field) for field in provenance_fields)
    )
    source_counts = Counter(str(row.get("source") or "unknown") for row in rows)
    version_counts = Counter(
        "known" if _nonempty(row, "source_version") else "unknown" for row in rows
    )
    status_counts = Counter(str(row.get("quality_status") or "unscored") for row in rows)
    content_hashes = [row.get("content_hash") for row in rows if _nonempty(row, "content_hash")]
    return {
        "manifest_version": MANIFEST_VERSION,
        "created_at": utc_now(),
        "asset_path": str(path),
        "asset_sha256": _sha256(path),
        "asset_bytes": path.stat().st_size,
        "stage": stage,
        "record_count": len(rows),
        "schema": _schema(rows),
        "required_fields": list(required),
        "identity_field": identity,
        "duplicate_identity_count": len(duplicate_ids),
        "duplicate_identity_examples": [str(value) for value in duplicate_ids[:20]],
        "missing_required_records": missing_required,
        "provenance_fields": list(provenance_fields),
        "provenance_complete_records": provenance_complete,
        "provenance_complete_rate": (provenance_complete / len(rows) if rows else 0.0),
        "source_counts": dict(sorted(source_counts.items())),
        "source_version_counts": dict(sorted(version_counts.items())),
        "quality_status_counts": dict(sorted(status_counts.items())),
        "distinct_content_hashes": len(set(content_hashes)),
        "valid": bool(rows) and not duplicate_ids and missing_required == 0,
        "validation_scope": "Schema, identity, provenance coverage, and file lineage. "
                            "Semantic correctness still requires execution or human review.",
    }


def publish_manifest(
    asset: Path,
    output: Path,
    stage: str,
    parent: tuple[Path, ...] = (),
    allow_invalid: bool = False,
) -> dict:
    """Write an immutable-by-default manifest next to an asset."""
    report = inspect_jsonl(asset, stage)
    report["parents"] = [
        {"path": str(path.resolve()), "sha256": _sha256(path)} for path in parent
    ]
    if not report["valid"] and not allow_invalid:
        raise ValueError(
            f"Asset failed {stage} contract: missing={report['missing_required_records']} "
            f"duplicate_ids={report['duplicate_identity_count']}"
        )
    write_json(output, report)
    return report
