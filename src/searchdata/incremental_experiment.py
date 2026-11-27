from __future__ import annotations

import json
import uuid
from pathlib import Path

from searchdata.lakehouse import STATE_COLUMNS, _snapshot, apply_events, start_lake_session
from searchdata.storage import read_jsonl, write_json, write_jsonl


def run_incremental_experiment(corpus: Path, output: Path, warehouse: Path, jar: Path) -> dict:
    """Controlled update replay on real source documents, not simulated user traffic."""
    documents = list(read_jsonl(corpus))
    if len(documents) < 200:
        raise ValueError("The update workload needs at least 200 source documents")
    output.mkdir(parents=True, exist_ok=True)
    modification_count = max(1, round(len(documents) * 0.01))
    deletion_count = max(1, round(len(documents) * 0.005))
    insertion_count = deletion_count
    metadata_count = max(1, round(len(documents) * 0.0025))
    base = [
        {
            **row,
            "doc_id": str(row.get("doc_id", row.get("_id"))),
            "revision": 1,
            "operation": "upsert",
        }
        for row in documents
    ]
    modifications = []
    intermediate = []
    for row in base[:modification_count]:
        intermediate.append(
            {**row, "revision": 2, "text": row["text"] + "\nIntermediate controlled revision."}
        )
        modifications.append(
            {**row, "revision": 3, "text": row["text"] + "\nLatest controlled revision."}
        )
    offset = modification_count
    deletions = [
        {"doc_id": row["doc_id"], "revision": 2, "operation": "delete"}
        for row in base[offset : offset + deletion_count]
    ]
    offset += deletion_count
    insertions = [
        {**row, "doc_id": "000-alias-" + row["doc_id"], "revision": 1}
        for row in base[offset : offset + insertion_count]
    ]
    offset += insertion_count
    metadata = [
        {**row, "revision": 2, "source": "controlled-metadata-update"}
        for row in base[offset : offset + metadata_count]
    ]
    # Newer records arrive before older versions; exact duplicate events are repeated.
    delta = modifications + list(reversed(intermediate)) + deletions + insertions + metadata
    delta += modifications[:10]
    stale = [{**row, "revision": 2} for row in intermediate[:5]] + [
        base[modification_count + index] for index in range(min(5, deletion_count))
    ]
    promotion = [
        {"doc_id": row["doc_id"], "revision": 2, "operation": "delete"} for row in insertions[:5]
    ]
    paths = {
        name: output / f"{name}.jsonl"
        for name in ("base", "delta", "history", "stale", "promotion", "final_history", "conflict")
    }
    for name, rows in {
        "base": base,
        "delta": delta,
        "history": base + delta,
        "stale": stale,
        "promotion": promotion,
        "final_history": base + delta + promotion,
        "conflict": [
            {**base[0], "revision": 10, "text": "conflicting payload one"},
            {**base[0], "revision": 10, "text": "conflicting payload two"},
        ],
    }.items():
        write_jsonl(paths[name], rows)
    identifier = "bench_" + uuid.uuid4().hex[:8]
    incremental_table, full_table, final_table = (
        identifier + "_inc",
        identifier + "_full",
        identifier + "_final",
    )
    spark = start_lake_session(warehouse, jar)

    def equivalent(left: str, right: str) -> dict:
        a = spark.table(f"lake.searchdata.{left}").select(*STATE_COLUMNS)
        b = spark.table(f"lake.searchdata.{right}").select(*STATE_COLUMNS)
        differences = a.exceptAll(b).count() + b.exceptAll(a).count()
        if differences:
            raise AssertionError(f"Incremental and full state differ in {differences} rows")
        return {
            "different_rows": differences,
            "state_rows": a.count(),
            "compared_columns": STATE_COLUMNS,
        }

    try:
        initial = apply_events(spark, paths["base"], incremental_table, output / "initial")
        changed = apply_events(spark, paths["delta"], incremental_table, output / "incremental")
        full = apply_events(spark, paths["history"], full_table, output / "full")
        first_equivalence = equivalent(incremental_table, full_table)
        replay = apply_events(spark, paths["delta"], incremental_table)
        delayed = apply_events(spark, paths["stale"], incremental_table)
        if replay["snapshot_before"] != replay["snapshot_after"] or replay["merge_rows"]:
            raise AssertionError("Replayed events modified the Iceberg table")
        if delayed["snapshot_before"] != delayed["snapshot_after"] or delayed["merge_rows"]:
            raise AssertionError("Delayed events modified newer state")
        promoted = apply_events(spark, paths["promotion"], incremental_table, output / "promoted")
        apply_events(spark, paths["final_history"], final_table)
        final_equivalence = equivalent(incremental_table, final_table)
        before = _snapshot(spark, f"lake.searchdata.{incremental_table}")
        conflict_rejected = False
        try:
            apply_events(spark, paths["conflict"], incremental_table)
        except ValueError as exc:
            conflict_rejected = "Conflicting payloads" in str(exc)
        if not conflict_rejected or before != _snapshot(
            spark, f"lake.searchdata.{incremental_table}"
        ):
            raise AssertionError("Conflicting revisions were not rejected without a commit")
        summary = {
            "workload": "Controlled updates of real corpus records; no real user traffic or online effect is claimed",
            "source_documents": len(base),
            "modifications": modification_count,
            "deletions": deletion_count,
            "insertions": insertion_count,
            "metadata_only": metadata_count,
            "initial": initial,
            "incremental": changed,
            "full_recomputation": full,
            "normalization_work_reduction": 1
            - changed["normalization_rows"] / full["normalization_rows"],
            "full_incremental_equivalence": first_equivalence,
            "replay": replay,
            "stale": delayed,
            "canonical_promotion": promoted,
            "promotion_equivalence": final_equivalence,
            "conflict_rejected_without_commit": conflict_rejected,
            "timing_note": "Separate measured Spark operations in one session; row-work reduction is not end-to-end speedup. Parquet serving export is still a full write.",
        }
        write_json(output / "summary.json", summary)
        # Compact machine-readable summary for progress output.
        print(
            json.dumps(
                {
                    "normalization_rows_full": full["normalization_rows"],
                    "normalization_rows_incremental": changed["normalization_rows"],
                    "normalization_work_reduction": summary["normalization_work_reduction"],
                    "equivalent": first_equivalence["different_rows"]
                    == final_equivalence["different_rows"]
                    == 0,
                    "replay_snapshot_unchanged": replay["snapshot_before"]
                    == replay["snapshot_after"],
                    "stale_snapshot_unchanged": delayed["snapshot_before"]
                    == delayed["snapshot_after"],
                    "conflict_rejected": conflict_rejected,
                },
                indent=2,
            )
        )
        return summary
    finally:
        spark.stop()
