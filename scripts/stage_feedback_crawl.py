"""Stage new crawl snapshots and training-query hits for the Spark document pool."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import pyarrow.parquet as pq

from prepare_midtraining_corpus import grams
from run_feedback_crawl import matches_signature, read, write


def matches_explicit_parameter(chunk, question):
    """Match an explicit keyword argument or code-formatted parameter to its definition heading."""
    headings = chunk.get('heading_path') or []
    if not headings:
        return False
    match = re.match(r'^\s*([A-Za-z_]\w*)\s+', headings[-1])
    if not match:
        return False
    name = re.escape(match.group(1))
    return bool(re.search(r'(?<!\w)' + name + r'\s*=|`' + name + r'`', question or ''))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--crawl', type=Path, required=True)
    p.add_argument('--plan', action='append', type=Path, required=True)
    p.add_argument('--reference', nargs=2, action='append', default=[])
    p.add_argument('--reference-jsonl', nargs=2, action='append', default=[], metavar=('PATH', 'FIELD'))
    p.add_argument('--output', type=Path, required=True)
    version = p.add_mutually_exclusive_group()
    version.add_argument('--target-version', help='Target version for the package described by this source')
    version.add_argument('--target-python', help='Legacy alias for a Python documentation target version')
    args = p.parse_args()
    refs = defaultdict(list)
    reference_count = 0
    for path, column in args.reference:
        for idx, text in enumerate(pq.read_table(path, columns=[column])[column].to_pylist()):
            reference_count += 1
            for gram in grams(text or ''):
                refs[gram].append((path, idx))
    for path, field in args.reference_jsonl:
        for idx, row in enumerate(read(Path(path))):
            if field not in row:
                raise ValueError(f'Missing reference field: {field}')
            reference_count += 1
            for gram in grams(row[field] or ''):
                refs[gram].append((path, idx))
    plans = [row for path in args.plan for row in read(path)]
    docs, chunks = read(args.crawl / 'documents.jsonl'), read(args.crawl / 'chunks.jsonl')
    docs_by_url = {d['source_url']: d for d in docs}
    if len(docs_by_url) != len(docs) or len({c['doc_id'] for c in chunks}) != len(chunks):
        raise ValueError('Duplicate document or chunk IDs')
    snapshots = []
    for doc in docs:
        actual = hashlib.sha256(Path(doc['raw_file']).read_bytes()).hexdigest()
        if actual != doc['raw_sha256']:
            raise ValueError('Raw snapshot does not match recorded hash')
        snapshots.append({k: doc[k] for k in ('source_url', 'raw_file', 'raw_sha256')})
    target_version = args.target_version or args.target_python
    targets = tuple(map(int, target_version.split('.'))) if target_version else None
    matched = defaultdict(lambda: {'verified_hits': 0, 'retrieval_score': 0.0,
                                   'training_query_ids': [], 'planned_api_queries': 0, 'match_kinds': []})
    for chunk in chunks:
        if chunk['source_url'] not in docs_by_url:
            raise ValueError('Chunk lacks a captured source document')
        overlap = Counter(ref for gram in grams(chunk['text']) for ref in refs.get(gram, ()))
        chunk['benchmark_overlap'] = max(overlap.values(), default=0) >= 3
        chunk['benchmark_overlap_check_status'] = 'checked' if reference_count else 'not_checked'
        chunk['benchmark_overlap_evidence'] = [
            {'reference_path': ref[0], 'row_index': ref[1], 'shared_ngrams': count}
            for ref, count in sorted(overlap.items(), key=lambda item: (-item[1], item[0])) if count >= 3
        ]
        versions = re.findall(r'(?:Added|New) in version (\d+\.\d+)', chunk['text'], re.I)
        chunk['version_incompatible'] = bool(targets and any(tuple(map(int, v.split('.'))) > targets for v in versions))
        chunk['version_check_status'] = ('not_checked' if targets is None else 'incompatible' if chunk['version_incompatible']
                                         else 'checked_explicit_markers' if versions else 'unknown')
        for row in plans:
            for rank, hit in enumerate(row['contexts'], 1):
                symbol = hit.get('planner_api', '')
                same_source = symbol and hit['source_url'] == chunk['source_url']
                signature_match = same_source and matches_signature(chunk, symbol)
                parameter_match = same_source and matches_explicit_parameter(chunk, row.get('question_text', ''))
                if signature_match or parameter_match:
                    entry = matched[chunk['doc_id']]
                    leaf = {'heading_path': (chunk.get('heading_path') or [])[-1:]}
                    kind = ('signature' if matches_signature(leaf, symbol) else 'definition_ancestor') if signature_match else 'explicit_parameter'
                    if kind not in entry['match_kinds']:
                        entry['match_kinds'].append(kind)
                    task = str(row['task_id'])
                    if task not in entry['training_query_ids']:
                        entry['training_query_ids'].append(task)
                        entry['retrieval_score'] += 1.0 / rank
                        entry['planned_api_queries'] += 1
    hits = [{'doc_id': key, **value} for key, value in matched.items()]
    if not hits:
        raise ValueError('No planned symbol matches in crawled chunks')
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in (('chunks', chunks), ('snapshots', snapshots), ('hits', hits)):
        write(args.output / (name + '.jsonl'), rows)
    summary = {'documents': len(docs), 'chunks': len(chunks), 'matched_chunks': len(hits),
               'reference_files': args.reference, 'reference_jsonl_files': args.reference_jsonl,
               'reference_count': reference_count, 'target_version': target_version,
               'explicitly_incompatible': sum(c['version_incompatible'] for c in chunks),
               'benchmark_overlap_candidates': sum(c['benchmark_overlap'] for c in chunks) if reference_count else None,
               'benchmark_overlap_check_status': 'checked' if reference_count else 'not_checked',
               'scope': 'Symbol presence is an unreviewed search signal; version checks only catch explicit markers.'}
    with (args.output / 'summary.json').open('x', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
