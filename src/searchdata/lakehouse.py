from __future__ import annotations

import re
import time
from pathlib import Path

from searchdata.storage import preserve_existing, utc_now, write_json

NORMALIZER_VERSION = "text-v2"
TEXT_FIELDS = ["title", "text", "source", "source_url", "fetched_at", "license"]
STATE_COLUMNS = [
    "doc_id",
    "revision",
    "operation",
    "event_digest",
    "raw_title",
    "raw_text",
    "raw_content_hash",
    "title",
    "text",
    "source",
    "source_url",
    "fetched_at",
    "license",
    "content_hash",
    "char_count",
    "quality_status",
    "duplicate_rank",
]


def start_lake_session(warehouse: Path, jar: Path, master: str = "local[4]"):
    from pyspark.sql import SparkSession

    if not jar.is_file():
        raise FileNotFoundError(f"Missing Iceberg runtime: {jar}")
    spark = (
        SparkSession.builder.master(master)
        .appName("search-data-incremental")
        .config("spark.jars", str(jar.resolve()))
        .config(
            "spark.sql.extensions",
            "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions",
        )
        .config("spark.sql.catalog.lake", "org.apache.iceberg.spark.SparkCatalog")
        .config("spark.sql.catalog.lake.type", "hadoop")
        .config("spark.sql.catalog.lake.warehouse", str(warehouse.resolve()))
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def _snapshot(spark, table: str) -> int | None:
    rows = spark.sql(
        f"SELECT snapshot_id FROM {table}.snapshots ORDER BY committed_at DESC LIMIT 1"
    ).collect()
    return rows[0][0] if rows else None


def apply_events(
    spark, input_path: Path, table_name: str, export: Path | None = None, min_chars: int = 0
) -> dict:
    """Apply ordered source revisions and recompute only affected duplicate groups.

    Revisions are connector-assigned per document, not wall-clock timestamps.
    Tombstones prevent a delayed old upsert from resurrecting a deleted document.
    One revision with different payloads is rejected before the table is modified.
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as f
    from pyspark.sql.types import LongType, StringType, StructField, StructType

    if not re.fullmatch(r"[a-z][a-z0-9_]*", table_name) or min_chars < 0:
        raise ValueError("Invalid table name or minimum length")
    table = f"lake.searchdata.{table_name}"
    spark.sql("CREATE NAMESPACE IF NOT EXISTS lake.searchdata")
    spark.sql(f"""CREATE TABLE IF NOT EXISTS {table} (
        doc_id STRING, revision BIGINT, operation STRING, event_digest STRING,
        raw_title STRING, raw_text STRING, raw_content_hash STRING,
        title STRING, text STRING, source STRING, source_url STRING, fetched_at STRING,
        license STRING, content_hash STRING, char_count INT, quality_status STRING,
        duplicate_rank INT
    ) USING iceberg PARTITIONED BY (bucket(8, doc_id))
    TBLPROPERTIES ('format-version'='2', 'write.merge.mode'='copy-on-write',
      'searchdata.normalizer-version'='{NORMALIZER_VERSION}', 'searchdata.min-chars'='{min_chars}')""")
    properties = {row[0]: row[1] for row in spark.sql(f"SHOW TBLPROPERTIES {table}").collect()}
    if properties.get("searchdata.normalizer-version") != NORMALIZER_VERSION or properties.get(
        "searchdata.min-chars"
    ) != str(min_chars):
        raise ValueError(
            "Normalization policy changed: rebuild into a new table from raw source data"
        )

    started = time.perf_counter()
    cached = []
    try:
        schema = StructType(
            [
                StructField(name, LongType() if name == "revision" else StringType(), True)
                for name in ["_id", "doc_id", "revision", "operation", *TEXT_FIELDS]
            ]
        )
        incoming = (
            spark.read.schema(schema)
            .option("mode", "FAILFAST")
            .json(str(input_path.resolve()))
            .select(
                f.coalesce("doc_id", "_id").alias("doc_id"),
                f.coalesce(f.col("revision"), f.lit(1)).cast("long").alias("revision"),
                f.coalesce(f.col("operation"), f.lit("upsert")).alias("operation"),
                *[f.coalesce(f.col(name), f.lit("")).alias(name) for name in TEXT_FIELDS],
            )
        )
        invalid = (
            incoming.filter(
                f.col("doc_id").isNull()
                | (f.length("doc_id") == 0)
                | (f.col("revision") < 1)
                | (~f.col("operation").isin("upsert", "delete"))
            )
            .limit(1)
            .count()
        )
        if invalid:
            raise ValueError(
                "Events need a nonempty ID, positive revision and upsert/delete operation"
            )
        incoming = incoming.withColumn(
            "event_digest", f.sha2(f.to_json(f.struct(*incoming.columns)), 256)
        ).cache()
        cached.append(incoming)
        input_count = incoming.count()
        if not input_count:
            raise ValueError("Empty event batch")
        if (
            incoming.groupBy("doc_id", "revision")
            .agg(f.countDistinct("event_digest").alias("variants"))
            .filter("variants > 1")
            .limit(1)
            .count()
        ):
            raise ValueError("Conflicting payloads for the same document revision")
        unique = incoming.dropDuplicates(["doc_id", "revision"])
        unique_count = unique.count()
        latest = (
            unique.withColumn(
                "position",
                f.row_number().over(Window.partitionBy("doc_id").orderBy(f.desc("revision"))),
            )
            .filter("position = 1")
            .drop("position")
            .cache()
        )
        cached.append(latest)
        latest_count = latest.count()
        previous = spark.table(table).cache()
        cached.append(previous)
        previous.count()
        snapshot_before = _snapshot(spark, table)
        joined = latest.alias("new").join(previous.alias("old"), "doc_id", "left")
        if (
            joined.filter(
                (f.col("new.revision") == f.col("old.revision"))
                & (f.col("new.event_digest") != f.col("old.event_digest"))
            )
            .limit(1)
            .count()
        ):
            raise ValueError("Existing document revision has a conflicting payload")
        replayed = joined.filter(f.col("new.revision") == f.col("old.revision")).count()
        stale = joined.filter(f.col("new.revision") < f.col("old.revision")).count()
        # Explicit selection avoids duplicate ID columns after the join.
        accepted = joined.filter(
            f.col("old.revision").isNull() | (f.col("new.revision") > f.col("old.revision"))
        ).select(
            f.col("doc_id"),
            *[f.col(f"new.{name}").alias(name) for name in latest.columns if name != "doc_id"],
        )
        accepted = accepted.withColumnRenamed("title", "raw_title").withColumnRenamed(
            "text", "raw_text"
        )
        accepted = accepted.withColumn(
            "raw_content_hash", f.sha2(f.to_json(f.struct("raw_title", "raw_text")), 256)
        ).cache()
        cached.append(accepted)
        accepted_count = accepted.count()
        normalization_rows = 0
        reused_rows = 0
        merge_rows = 0
        affected_group_rows = 0
        if accepted_count:
            active = (
                accepted.filter("operation = 'upsert'")
                .alias("new")
                .join(
                    previous.select(
                        "doc_id",
                        "raw_content_hash",
                        "operation",
                        "title",
                        "text",
                        "content_hash",
                        "char_count",
                        "quality_status",
                    ).alias("old"),
                    "doc_id",
                    "left",
                )
            )
            needs = (
                f.col("old.raw_content_hash").isNull()
                | (f.col("old.operation") == "delete")
                | (f.col("new.raw_content_hash") != f.col("old.raw_content_hash"))
            )
            to_process = active.filter(needs).select(
                "doc_id",
                *[
                    f.col(f"new.{name}").alias(name)
                    for name in accepted.columns
                    if name != "doc_id"
                ],
            )
            normalization_rows = to_process.count()
            normalized = (
                to_process.withColumn("title", f.trim("raw_title"))
                .withColumn(
                    "text",
                    f.trim(
                        f.regexp_replace(
                            f.regexp_replace("raw_text", r"\r\n?", "\n"),
                            r"[\x00-\x08\x0b\x0c\x0e-\x1f]",
                            "",
                        )
                    ),
                )
                .withColumn("content_hash", f.sha2(f.to_json(f.struct("title", "text")), 256))
                .withColumn("char_count", f.length("text"))
                .withColumn(
                    "quality_status",
                    f.when(f.col("char_count") == 0, "empty")
                    .when(f.col("char_count") < min_chars, "too_short")
                    .otherwise("accepted"),
                )
                .withColumn("duplicate_rank", f.lit(None).cast("int"))
            ).select(*STATE_COLUMNS)
            reused = (
                active.filter(~needs)
                .select(
                    f.col("doc_id"),
                    *[
                        f.col(f"new.{name}").alias(name)
                        for name in accepted.columns
                        if name != "doc_id"
                    ],
                    *[
                        f.col(f"old.{name}").alias(name)
                        for name in [
                            "title",
                            "text",
                            "content_hash",
                            "char_count",
                            "quality_status",
                        ]
                    ],
                    f.lit(None).cast("int").alias("duplicate_rank"),
                )
                .select(*STATE_COLUMNS)
            )
            reused_rows = reused.count()
            tombstones = accepted.filter("operation = 'delete'")
            for name, expression in {
                "title": f.lit(""),
                "text": f.lit(""),
                "content_hash": f.lit(None).cast("string"),
                "char_count": f.lit(0),
                "quality_status": f.lit("deleted"),
                "duplicate_rank": f.lit(None).cast("int"),
            }.items():
                tombstones = tombstones.withColumn(name, expression)
            updated = (
                normalized.unionByName(reused)
                .unionByName(tombstones.select(*STATE_COLUMNS))
                .cache()
            )
            cached.append(updated)
            accepted_ids = accepted.select("doc_id")
            affected_hashes = (
                previous.join(accepted_ids, "doc_id")
                .select("content_hash")
                .union(updated.select("content_hash"))
                .filter("content_hash IS NOT NULL")
                .distinct()
            )
            siblings = (
                previous.join(accepted_ids, "doc_id", "left_anti")
                .filter("operation = 'upsert'")
                .join(affected_hashes, "content_hash", "inner")
                .select(*STATE_COLUMNS)
            )
            members = siblings.unionByName(updated.filter("operation = 'upsert'")).withColumn(
                "duplicate_rank",
                f.row_number().over(Window.partitionBy("content_hash").orderBy("doc_id")),
            )
            affected_group_rows = members.count()
            patch = members.unionByName(updated.filter("operation = 'delete'")).select(
                *STATE_COLUMNS
            )
            patch = (
                patch.alias("new")
                .join(
                    previous.select("doc_id", "event_digest", "duplicate_rank").alias("old"),
                    "doc_id",
                    "left",
                )
                .filter(
                    f.col("old.event_digest").isNull()
                    | (f.col("new.event_digest") != f.col("old.event_digest"))
                    | (~f.col("new.duplicate_rank").eqNullSafe(f.col("old.duplicate_rank")))
                )
                .select(
                    f.col("doc_id"),
                    *[
                        f.col(f"new.{name}").alias(name)
                        for name in STATE_COLUMNS
                        if name != "doc_id"
                    ],
                )
            )
            # Materialize the patch before modifying its source Iceberg table.
            patch = patch.localCheckpoint(eager=True)
            cached.append(patch)
            merge_rows = patch.count()
            patch.createOrReplaceTempView("document_patch")
            spark.sql(f"""MERGE INTO {table} target USING document_patch source
                ON target.doc_id = source.doc_id
                WHEN MATCHED THEN UPDATE SET *
                WHEN NOT MATCHED THEN INSERT *""")
            spark.catalog.refreshTable(table)
        current = spark.table(table)
        active_count = current.filter("operation = 'upsert'").count()
        snapshot_after = _snapshot(spark, table)
        export_started = time.perf_counter()
        export_written = False
        if export is not None:
            export.mkdir(parents=True, exist_ok=True)
            if merge_rows or not (export / "documents").exists():
                preserve_existing(export / "documents")
                current.filter("operation = 'upsert' AND quality_status = 'accepted'").write.mode(
                    "errorifexists"
                ).parquet(str((export / "documents").resolve()))
                export_written = True
        export_seconds = time.perf_counter() - export_started
        commit_summary = {}
        if snapshot_after is not None and snapshot_after != snapshot_before:
            commit_summary = spark.sql(
                f"SELECT summary FROM {table}.snapshots WHERE snapshot_id = {snapshot_after}"
            ).first()[0]
        report = {
            "created_at": utc_now(),
            "table": table,
            "normalizer_version": NORMALIZER_VERSION,
            "input_events": input_count,
            "duplicate_input_events": input_count - unique_count,
            "superseded_in_batch": unique_count - latest_count,
            "stale_events": stale,
            "replayed_events": replayed,
            "accepted_events": accepted_count,
            "normalization_rows": normalization_rows,
            "reused_normalization_rows": reused_rows,
            "affected_duplicate_group_rows": affected_group_rows,
            "merge_rows": merge_rows,
            "active_documents": active_count,
            "tombstones": current.filter("operation = 'delete'").count(),
            "snapshot_before": snapshot_before,
            "snapshot_after": snapshot_after,
            "elapsed_seconds": time.perf_counter() - started,
            "export_seconds": export_seconds,
            "export_written": export_written,
            "iceberg_commit_summary": commit_summary,
            "cost_boundary": "Normalization is reused per document; duplicate ranks are recalculated for old/new affected hash groups. Iceberg MERGE rewrites affected data files. Optional Parquet export still writes a full serving snapshot.",
        }
        if export is not None:
            write_json(export / "ingest_report.json", report)
        return report
    finally:
        for frame in reversed(cached):
            frame.unpersist()


def ingest_events(
    input_path: Path,
    warehouse: Path,
    table_name: str,
    jar: Path,
    export: Path | None = None,
    master: str = "local[4]",
) -> dict:
    spark = start_lake_session(warehouse, jar, master)
    try:
        return apply_events(spark, input_path, table_name, export)
    finally:
        spark.stop()
