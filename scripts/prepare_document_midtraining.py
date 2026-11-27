"""Freeze training-feedback search results and pack matched document continuation corpora."""
import argparse
import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from prepare_midtraining_corpus import grams, read, write


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(args):
    import pyarrow.parquet as pq

    training_ids = {r['task_id'] for r in read(args.training)}
    references = defaultdict(list)
    for index, (path, column) in enumerate(args.reference):
        for offset, text in enumerate(pq.read_table(path, columns=[column])[column].to_pylist()):
            for gram in grams(text or ''):
                references[gram].append((index, offset))

    snapshots, chunks = {}, {}
    for chunk_path, collection in args.source:
        collection = Path(collection)
        for document in read(collection / 'corpus.jsonl'):
            recorded = Path(document['raw_file'].replace('\\', '/'))
            run_id = document.get('raw_run_id', recorded.parent.name)
            snapshot = collection / 'raw' / run_id / recorded.name
            url = document['source_url']
            if url in snapshots:
                raise ValueError(f'Duplicate source URL: {url}')
            digest = sha(snapshot)
            if document.get('raw_sha256', digest) != digest:
                raise ValueError(f'Snapshot hash mismatch: {snapshot}')
            snapshots[url] = {'source_url': url, 'raw_file': str(snapshot), 'raw_sha256': digest,
                              'crawl_run_id': run_id, 'fetched_at': document.get('raw_fetched_at', document['fetched_at'])}
        for row in read(Path(chunk_path)):
            doc_id = row['doc_id']
            if doc_id in chunks or row['source_url'] not in snapshots:
                raise ValueError(f'Duplicate chunk or missing crawl lineage: {doc_id}')
            overlaps = Counter(i for gram in grams(row['text']) for i in references.get(gram, ()))
            note = row.get('documented_api_version') or {}
            introduced = [note.get('added_in_version', '')]
            introduced += re.findall(r'(?:Added|New) in version (\d+\.\d+)', row['text'], re.I)
            row['benchmark_overlap'] = max(overlaps.values(), default=0) >= 3
            row['version_incompatible'] = any(tuple(map(int, v.split('.')[:2])) > (3, 10)
                                              for v in introduced if re.fullmatch(r'\d+\.\d+(?:\.\d+)?', v))
            chunks[doc_id] = row

    manifest = json.loads(args.feedback_gate.read_text(encoding='utf-8')) if args.feedback_gate else {'partitions': []}
    accepted = {row['task_id']: row for part in manifest['partitions']
                for row in read(args.feedback_gate.parent / part['file']) if row['decision'] == 'accepted'}
    if (not accepted and not args.allow_unreviewed_search) or not accepted.keys() <= training_ids:
        raise ValueError('Feedback gate must supply accepted training IDs')
    hits, seen = {}, set()
    for path in args.plan:
        for row in read(path):
            task_id = row['task_id']
            if task_id not in training_ids or task_id in seen:
                raise ValueError(f'Duplicate or non-training search query: {task_id}')
            seen.add(task_id)
            for rank, hit in enumerate(row['contexts'], 1):
                doc_id = hit['doc_id']
                if doc_id not in chunks:
                    continue
                if hit['text'] != chunks[doc_id]['text'] or hit['source_url'] != chunks[doc_id]['source_url']:
                    raise ValueError(f'Search hit differs from crawled chunk: {doc_id}')
                stats = hits.setdefault(doc_id, {'doc_id': doc_id, 'retrieval_score': 0.0, 'verified_hits': 0,
                                                 'training_query_ids': [], 'planned_api_queries': 0})
                stats['training_query_ids'].append(task_id)
                stats['retrieval_score'] += 1 / rank
                stats['planned_api_queries'] += bool(hit.get('planner_api'))
                stats['verified_hits'] += accepted.get(task_id, {}).get('doc_id') == doc_id
    if not accepted.keys() <= seen or not hits or (not args.allow_unreviewed_search and not any(h['verified_hits'] for h in hits.values())):
        raise ValueError('Search plans must cover accepted feedback and match some source chunks')
    args.output.mkdir(parents=True, exist_ok=False)
    inputs = {name: write(args.output / f'{name}.jsonl', rows) for name, rows in
              [('chunks', chunks.values()), ('snapshots', snapshots.values()), ('hits', hits.values())]}
    report = {'chunks': len(chunks), 'verified_snapshots': len(snapshots), 'training_queries': len(seen),
              'retrieved_chunks': len(hits), 'gate_accepted_training_queries': len(accepted), 'files_sha256': inputs,
              'feedback_gate_sha256': sha(args.feedback_gate) if args.feedback_gate else None,
              'search_hits_reviewed': bool(args.feedback_gate), 'search_plans_sha256': {str(p): sha(p) for p in args.plan},
              'reference_files_sha256': {path: sha(Path(path)) for path, _ in args.reference},
              'scope': 'Benchmark reference screening only. Evaluation results are excluded from the query plans.'}
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


def pack(args):
    import numpy as np
    from transformers import AutoTokenizer

    length = 512
    rng = random.Random(args.seed)
    pool_path = args.spark_output / 'pool.jsonl'
    pool_manifest = args.spark_output / 'manifest.json'
    if sha(pool_path) != json.loads(pool_manifest.read_text(encoding='utf-8'))['pool_sha256']:
        raise ValueError('Spark document pool hash mismatch')
    pool = read(pool_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    groups = defaultdict(lambda: {'targeted': [], 'uniform': []})
    for offset in range(0, len(pool), 64):
        rows = pool[offset:offset + 64]
        encoded = tokenizer([r['text'] for r in rows], add_special_tokens=False,
                            truncation=False, return_attention_mask=False)['input_ids']
        for row, ids in zip(rows, encoded, strict=True):
            if ids:
                stratum = (row['source_url'], bool(row['code_blocks']))
                arm = 'targeted' if row['retrieval_score'] else 'uniform'
                groups[stratum][arm].append((row, [*ids, tokenizer.eos_token_id]))
    doc_streams = {'targeted': [], 'uniform': []}
    spans = {arm: [] for arm in doc_streams}
    quotas = []
    for (url, examples), group in sorted(groups.items()):
        quota = min(sum(len(ids) for _, ids in items) for items in group.values())
        if not quota:
            continue
        group['targeted'].sort(key=lambda pair: (-pair[0]['verified_hits'], -pair[0]['planned_api_queries'],
                                                 -pair[0]['retrieval_score'], pair[0]['doc_id']))
        rng.shuffle(group['uniform'])
        quotas.append({'source_url': url, 'has_code_example': examples, 'tokens': quota})
        for arm, items in group.items():
            stop = len(doc_streams[arm]) + quota
            for row, ids in items:
                start = len(doc_streams[arm])
                remaining = stop - start
                if not remaining:
                    break
                # Keep an EOS at the stratum boundary even when the last chunk is shortened.
                doc_streams[arm].extend(ids if len(ids) <= remaining else ids[:remaining - 1] + [tokenizer.eos_token_id])
                spans[arm].append({key: row[key] for key in ('doc_id', 'source_url', 'raw_sha256', 'raw_file',
                    'crawl_run_id', 'source_version', 'parser_version', 'text_sha256', 'training_query_ids')} |
                    {'start': start, 'end': len(doc_streams[arm]), 'shortened': len(ids) > remaining})

    available = len(doc_streams['targeted']) // length
    if available < 8 or available >= args.steps:
        raise ValueError(f'Document block count {available} outside usable range for {args.steps} steps')
    # Interleave source blocks at identical positions in every arm before the trainer shuffles them.
    doc_blocks = set(rng.sample(range(args.steps), available))
    base_manifest = json.loads((args.base_tokens / 'summary.json').read_text(encoding='utf-8'))
    for field, item in base_manifest['datasets'].items():
        if sha(args.base_tokens / f'{field.replace("_", "-")}.npy') != item['sha256']:
            raise ValueError(f'Midtraining replay hash mismatch: {field}')
    replay = np.load(args.base_tokens / 'code-train.npy', mmap_mode='r', allow_pickle=False)
    replay_blocks = rng.sample(range(len(replay) // length), args.steps)
    args.output.mkdir(parents=True, exist_ok=False)
    for arm in ('replay', 'uniform', 'targeted'):
        directory = args.output / arm
        directory.mkdir()
        streams = base_manifest['datasets'].copy()
        for name in ('code-validation.npy', 'wiki-train.npy', 'wiki-validation.npy'):
            shutil.copyfile(args.base_tokens / name, directory / name)
        data = np.empty((args.steps, length), dtype=np.uint32)
        index = 0
        block_trace = []
        for block, replay_block in enumerate(replay_blocks):
            if arm != 'replay' and block in doc_blocks:
                data[block] = doc_streams[arm][index:index + length]
                block_trace.append({'block': block, 'source': 'web', 'source_start': index})
                index += length
            else:
                start = replay_block * length
                data[block] = replay[start:start + length]
                block_trace.append({'block': block, 'source': 'code_replay', 'source_start': start})
        if arm != 'replay' and index != available * length:
            raise ValueError('Document block packing lost tokens')
        target = directory / 'code-train.npy'
        with target.open('xb') as stream:
            np.save(stream, data.reshape(-1), allow_pickle=False)
        streams['code_train'] = {'tokens_including_eos': int(data.size), 'sha256': sha(target)}
        trace_hash = write(directory / 'block-sources.jsonl', block_trace)
        source_hash = write(directory / 'document-spans.jsonl',
                            [{**row, 'end': min(row['end'], index), 'shortened': row['shortened'] or row['end'] > index}
                             for row in spans.get(arm, []) if row['start'] < index])
        report = {**base_manifest, 'source': str(args.spark_output), 'datasets': streams, 'arm': arm,
                  'steps': args.steps, 'sequence_length': length, 'document_input_tokens': index, 'replay_input_tokens': int(data.size) - index,
                  'block_sources_sha256': trace_hash, 'document_spans_sha256': source_hash,
                  'spark_manifest_sha256': sha(pool_manifest)}
        (directory / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    report = {'steps': args.steps, 'sequence_length': length, 'document_blocks': available,
              'input_tokens_per_arm': args.steps * length, 'document_input_tokens_per_web_arm': available * length,
              'discarded_tail_tokens_per_web_arm': len(doc_streams['targeted']) % length, 'strata_before_tail_drop': quotas,
              'seed': args.seed, 'corpus_manifest_sha256': {arm: sha(args.output / arm / 'summary.json')
                                                          for arm in ('replay', 'uniform', 'targeted')}}
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    stage_parser = commands.add_parser('stage')
    stage_parser.add_argument('--source', nargs=2, action='append', required=True, metavar=('CHUNKS', 'COLLECTION'))
    stage_parser.add_argument('--reference', nargs=2, action='append', required=True, metavar=('PARQUET', 'CODE_COLUMN'))
    stage_parser.add_argument('--plan', type=Path, action='append', required=True)
    stage_parser.add_argument('--feedback-gate', type=Path)
    stage_parser.add_argument('--allow-unreviewed-search', action='store_true',
                              help='Use retrieval hits as unreviewed candidates, not verified answers.')
    stage_parser.add_argument('--training', type=Path, required=True)
    stage_parser.add_argument('--output', type=Path, required=True)
    stage_parser.set_defaults(run=stage)
    pack_parser = commands.add_parser('pack')
    for name in ('spark-output', 'base-tokens', 'model', 'output'):
        pack_parser.add_argument('--' + name, type=Path, required=True)
    pack_parser.add_argument('--steps', type=int, default=384)
    pack_parser.add_argument('--seed', type=int, default=42)
    pack_parser.set_defaults(run=pack)
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
