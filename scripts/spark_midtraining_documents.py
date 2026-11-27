"""Join crawled chunks with verified snapshots and training-feedback search hits."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.window import Window


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('chunks', 'snapshots', 'hits', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--keep-short-signatures', action='store_true')
    parser.add_argument('--exclude-oversized', action='store_true', help='Optionally exclude chunks exceeding the parser chunk target')
    parser.add_argument('--output-format', choices=('jsonl', 'parquet'), default='jsonl',
                        help='Use parquet for distributed output without collecting all records to the driver')
    args = parser.parse_args()
    output_path = args.output
    spark = SparkSession.builder.appName('MidtrainingDocumentPool').getOrCreate()
    spark.sparkContext.setLogLevel('WARN')
    chunks, snapshots, hits = [spark.read.json(str(path)) for path in (args.chunks, args.snapshots, args.hits)]
    for frame, key in ((chunks, 'doc_id'), (snapshots, 'source_url'), (hits, 'doc_id')):
        if args.output_format == 'jsonl':
            keys = [row[0] for row in frame.select(key).limit(10001).collect()]
            if not keys or len(keys) > 10000 or None in keys or len(keys) != len(set(keys)):
                raise ValueError(f'Invalid bounded {key} input in document pool')
        else:
            if not frame.limit(1).count() or frame.filter(F.col(key).isNull()).limit(1).count():
                raise ValueError(f'Empty or null {key} input in document pool')
            if frame.groupBy(key).count().filter(F.col('count') > 1).limit(1).count():
                raise ValueError(f'Duplicate {key} input in document pool')
        if frame is chunks:
            chunk_count = len(keys) if args.output_format == 'jsonl' else frame.count()
    if args.output_format == 'jsonl':
        joined = chunks.join(F.broadcast(snapshots), 'source_url', 'left').join(F.broadcast(hits), 'doc_id', 'left')
    else:
        joined = chunks.join(snapshots, 'source_url', 'left').join(hits, 'doc_id', 'left')
    short = F.length(F.trim('text')) < 120
    # Structured definitions can be short while carrying both a parameter
    # signature and its description. Preserve these units instead of using
    # character length as a proxy for usefulness.
    structured_definitions = 'block_kinds' in chunks.columns
    if structured_definitions:
        complete_definition = (F.array_contains(F.col('block_kinds'), 'signature') &
                               F.array_contains(F.col('block_kinds'), 'text'))
        short = short & ~F.coalesce(complete_definition, F.lit(False))
    if args.keep_short_signatures:
        signature = F.col('text').rlike(r'^#{1,6}\s+[^\n]+\(#\w+(?:\.\w+)* "Link to this definition"\)')
        short = short & ~signature
    oversized = F.col('oversized_atomic_block') if args.exclude_oversized else F.lit(False)
    gated = joined.withColumn('decision',
        F.when(F.col('raw_sha256').isNull(), 'missing_snapshot')
         .when(F.col('benchmark_overlap'), 'benchmark_overlap')
         .when(F.col('version_incompatible'), 'incompatible_version')
         .when(oversized, 'oversized_atomic_block')
         .when(short, 'short_fragment')
         .otherwise('eligible'))
    eligible = gated.filter(F.col('decision') == 'eligible').withColumn(
        'text_sha256', F.sha2(F.regexp_replace(F.trim('text'), r'\s+', ' '), 256))
    # Prefer the retrieved copy when identical text occurs at more than one anchor.
    if args.output_format == 'jsonl':
        preferred = eligible.withColumn('kept_order', F.struct(
            -F.coalesce('verified_hits', F.lit(0)), -F.coalesce('retrieval_score', F.lit(0.0)), F.col('doc_id')))
        a = preferred.alias('a')
        b = F.broadcast(preferred.select('text_sha256', 'source_url', 'kept_order')).alias('b')
        same_duplicate = F.col('a.text_sha256') == F.col('b.text_sha256')
        if structured_definitions:
            # Keep per-page provenance for identical short definitions. A later
            # training export can collapse text while retaining source links.
            same_duplicate = same_duplicate & (F.col('a.source_url') == F.col('b.source_url'))
        selected = a.join(b, same_duplicate &
                          (F.col('a.kept_order') > F.col('b.kept_order')), 'left_anti').drop('kept_order')
    else:
        dedup_keys = ('source_url', 'text_sha256') if structured_definitions else ('text_sha256',)
        order = Window.partitionBy(*dedup_keys).orderBy(
            F.coalesce('verified_hits', F.lit(0)).desc(),
            F.coalesce('retrieval_score', F.lit(0.0)).desc(), F.col('doc_id').asc())
        selected = eligible.withColumn('_duplicate_rank', F.row_number().over(order)).filter(
            F.col('_duplicate_rank') == 1).drop('_duplicate_rank')

    if args.output_format == 'jsonl':
        counts = Counter(r.decision for r in gated.select('decision').collect())
        records = [row.asDict(recursive=True) for row in selected.collect()]
        selected_count = len(records)
        if selected_count != len({r['doc_id'] for r in records}):
            raise ValueError('Duplicate candidate IDs after snapshot and retrieval joins')
    else:
        counts = Counter({r['decision']: r['count'] for r in gated.groupBy('decision').count().collect()})
        selected_count = selected.count()
        if selected.groupBy('doc_id').count().filter(F.col('count') > 1).limit(1).count():
            raise ValueError('Duplicate candidate IDs after snapshot and retrieval joins')
    counts['duplicate_text'] = counts.pop('eligible', 0) - selected_count
    counts['eligible'] = selected_count
    if not selected_count or counts['missing_snapshot'] or sum(counts.values()) != chunk_count:
        raise ValueError(f'Invalid source coverage or candidate counts: {counts}')
    output_path.mkdir(parents=True, exist_ok=False)
    if args.output_format == 'parquet':
        pool = output_path / 'pool.parquet'
        selected.write.mode('errorifexists').parquet(str(pool))
        pool_sha256 = None
    else:
        pool = output_path / 'pool.jsonl'
        with pool.open('x', encoding='utf-8') as stream:
            for record in sorted(records, key=lambda row: row['doc_id']):
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        pool_sha256 = hashlib.sha256(pool.read_bytes()).hexdigest()
    manifest = {'decisions': dict(counts), 'keep_short_signatures': args.keep_short_signatures,
                'exclude_oversized': args.exclude_oversized,
                'preserve_structured_definitions': structured_definitions,
                'deduplication_scope': 'within_source' if structured_definitions else 'global_text',
                'pool_sha256': pool_sha256, 'output_format': args.output_format,
                'physical_plan': selected._jdf.queryExecution().executedPlan().toString()}
    with (output_path / 'manifest.json').open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, indent=2)
    print('SPARK_DOCUMENT_POOL ' + json.dumps(dict(counts)), flush=True)
    spark.stop()


if __name__ == '__main__':
    main()
