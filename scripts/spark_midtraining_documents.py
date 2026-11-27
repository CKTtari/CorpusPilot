"""Join crawled chunks with verified snapshots and training-feedback search hits."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from pyspark.sql import SparkSession, functions as F


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('chunks', 'snapshots', 'hits', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--keep-short-signatures', action='store_true')
    args = parser.parse_args()
    output_path = args.output
    spark = SparkSession.builder.appName('MidtrainingDocumentPool').getOrCreate()
    spark.sparkContext.setLogLevel('WARN')
    chunks, snapshots, hits = [spark.read.json(str(path)) for path in (args.chunks, args.snapshots, args.hits)]
    for frame, key in ((chunks, 'doc_id'), (snapshots, 'source_url'), (hits, 'doc_id')):
        keys = [row[0] for row in frame.select(key).limit(10001).collect()]
        if not keys or len(keys) > 10000 or None in keys or len(keys) != len(set(keys)):
            raise ValueError(f'Invalid bounded {key} input in document pool')
        if frame is chunks:
            chunk_count = len(keys)
    joined = chunks.join(F.broadcast(snapshots), 'source_url', 'left')
    joined = joined.join(F.broadcast(hits), 'doc_id', 'left')
    short = F.length(F.trim('text')) < 120
    if args.keep_short_signatures:
        signature = F.col('text').rlike(r'^#{1,6}\s+[^\n]+\(#\w+(?:\.\w+)* "Link to this definition"\)')
        short = short & ~signature
    gated = joined.withColumn('decision',
        F.when(F.col('raw_sha256').isNull(), 'missing_snapshot')
         .when(F.col('benchmark_overlap'), 'benchmark_overlap')
         .when(F.col('version_incompatible'), 'incompatible_version')
         .when(F.col('oversized_atomic_block'), 'oversized_atomic_block')
         .when(short, 'short_fragment')
         .otherwise('eligible'))
    eligible = gated.filter(F.col('decision') == 'eligible').withColumn(
        'text_sha256', F.sha2(F.regexp_replace(F.trim('text'), r'\s+', ' '), 256))
    # Prefer the retrieved copy when identical text occurs at more than one anchor.
    preferred = eligible.withColumn('kept_order', F.struct(
        -F.coalesce('verified_hits', F.lit(0)), -F.coalesce('retrieval_score', F.lit(0.0)), F.col('doc_id')))
    a = preferred.alias('a')
    b = F.broadcast(preferred.select('text_sha256', 'kept_order')).alias('b')
    selected = a.join(b, (F.col('a.text_sha256') == F.col('b.text_sha256')) &
                      (F.col('a.kept_order') > F.col('b.kept_order')), 'left_anti').drop('kept_order')

    counts = Counter(r.decision for r in gated.select('decision').collect())
    records = [row.asDict(recursive=True) for row in selected.collect()]
    if len(records) != len({r['doc_id'] for r in records}):
        raise ValueError('Duplicate candidate IDs after snapshot and retrieval joins')
    counts['duplicate_text'] = counts.pop('eligible', 0) - len(records)
    counts['eligible'] = len(records)
    if not records or counts['missing_snapshot'] or sum(counts.values()) != chunk_count:
        raise ValueError(f'Invalid source coverage or candidate counts: {counts}')
    output_path.mkdir(parents=True, exist_ok=False)
    pool = output_path / 'pool.jsonl'
    with pool.open('x', encoding='utf-8') as stream:
        for record in sorted(records, key=lambda row: row['doc_id']):
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    manifest = {'decisions': dict(counts), 'keep_short_signatures': args.keep_short_signatures,
                'pool_sha256': hashlib.sha256(pool.read_bytes()).hexdigest(),
                'physical_plan': selected._jdf.queryExecution().executedPlan().toString()}
    with (output_path / 'manifest.json').open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, indent=2)
    print('SPARK_DOCUMENT_POOL ' + json.dumps(dict(counts)), flush=True)
    spark.stop()


if __name__ == '__main__':
    main()
