from __future__ import annotations

import os
import time
from pathlib import Path

from searchdata.storage import preserve_existing, utc_now, write_json


def curate_spark(
    input_path: Path,
    output: Path,
    master: str = "local[4]",
    min_chars: int = 0,
    drop_exact_duplicates: bool = False,
) -> dict:
    """Run distributed SQL transforms and write Parquet directly with Spark.

    Benchmark IDs are preserved by default. Duplicate deletion is an explicit
    intervention and never changes the original evaluation judgments.
    """
    from pyspark.sql import SparkSession, Window
    from pyspark.sql import functions as f
    from pyspark.sql.types import StringType, StructField, StructType

    if min_chars < 0:
        raise ValueError("min_chars must be nonnegative")
    started = time.perf_counter()
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    spark = (
        SparkSession.builder.master(master)
        .appName("search-data-curation")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    session_ready = time.perf_counter()
    cached = []
    try:
        fields = ["_id", "doc_id", "title", "text", "source", "source_url", "fetched_at", "license"]
        schema = StructType([StructField(name, StringType(), True) for name in fields])
        raw = spark.read.schema(schema).json(str(input_path.resolve())).cache()
        cached.append(raw)
        raw_count = raw.count()
        if not raw_count:
            raise ValueError("No input documents")
        clean_text = f.trim(
            f.regexp_replace(
                f.regexp_replace(f.coalesce(f.col("text"), f.lit("")), r"\r\n?", "\n"),
                r"[\x00-\x08\x0b\x0c\x0e-\x1f]",
                "",
            )
        )
        normalized = raw.select(
            f.coalesce(f.col("doc_id"), f.col("_id")).alias("doc_id"),
            f.trim(f.coalesce(f.col("title"), f.lit(""))).alias("title"),
            clean_text.alias("text"),
            *[f.coalesce(f.col(name), f.lit("")).alias(name) for name in fields[4:]],
        )
        if normalized.filter(f.col("doc_id").isNull() | (f.length("doc_id") == 0)).limit(1).count():
            raise ValueError("Missing document IDs")
        if normalized.groupBy("doc_id").count().filter("count > 1").limit(1).count():
            raise ValueError("Input contains repeated IDs; resolve revisions before curation")
        enriched = (
            normalized.withColumn("char_count", f.length("text"))
            .withColumn("content_hash", f.sha2(f.concat_ws("\n", "title", "text"), 256))
            .withColumn(
                "duplicate_rank",
                f.row_number().over(Window.partitionBy("content_hash").orderBy("doc_id")),
            )
            .withColumn(
                "quality_status",
                f.when(f.col("char_count") == 0, "empty")
                .when(f.col("char_count") < min_chars, "too_short")
                .otherwise("accepted"),
            )
            .cache()
        )
        cached.append(enriched)
        statuses = {
            row["quality_status"]: row["count"]
            for row in enriched.groupBy("quality_status").count().collect()
        }
        duplicate_count = enriched.filter("duplicate_rank > 1").count()
        retained = enriched.filter("quality_status = 'accepted'")
        if drop_exact_duplicates:
            retained = retained.filter("duplicate_rank = 1")
        retained_count = retained.count()
        if not retained_count:
            raise ValueError("All documents were filtered out")
        output.mkdir(parents=True, exist_ok=True)
        preserve_existing(output / "query-plan.txt")
        (output / "query-plan.txt").write_text(
            retained._jdf.queryExecution().toString(), encoding="utf-8"
        )
        preserve_existing(output / "documents")
        preserve_existing(output / "quality")
        retained.write.mode("errorifexists").parquet(str((output / "documents").resolve()))
        enriched.select("doc_id", "content_hash", "duplicate_rank", "quality_status").write.mode(
            "errorifexists"
        ).parquet(str((output / "quality").resolve()))
        report = {
            "created_at": utc_now(),
            "engine": "spark",
            "spark_version": spark.version,
            "master": master,
            "input": str(input_path.resolve()),
            "output": str(output.resolve()),
            "raw_documents": raw_count,
            "retained_documents": retained_count,
            "quality_status_counts": statuses,
            "exact_duplicate_documents": duplicate_count,
            "drop_exact_duplicates": drop_exact_duplicates,
            "min_chars": min_chars,
            "session_startup_seconds": session_ready - started,
            "processing_and_write_seconds": time.perf_counter() - session_ready,
            "normalization": "Normalize line endings and remove control characters; preserve internal spacing, code indentation and document IDs.",
            "not_implemented": [
                "near-duplicate removal",
                "incremental merge",
                "training sample generation",
            ],
        }
        write_json(output / "quality_report.json", report)
        return report
    finally:
        for frame in cached:
            frame.unpersist()
        spark.stop()
