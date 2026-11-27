"""Search catalog-selected local datasets using model failure tasks and preserve provenance."""
import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import pyarrow.parquet as pq
from searchdata.retrieval import BM25Index


def read_jsonl(path):
    with path.open(encoding='utf8') as f:
        return [json.loads(line) for line in f if line.strip()]


def normalized_code(value):
    try:
        return ast.dump(ast.parse(value), include_attributes=False)
    except (SyntaxError, ValueError, TypeError):
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--failures', type=Path, required=True)
    p.add_argument('--decisions', type=Path, required=True)
    p.add_argument('--catalog', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--top-k', type=int, default=10)
    p.add_argument('--exclude-identical-code', action='store_true', help='Exclude same-source examples with identical parsed Python code')
    args = p.parse_args()
    if args.top_k < 1:
        raise ValueError('top-k must be positive')
    failures = {str(x['task_id']): x for x in read_jsonl(args.failures)}
    decisions = read_jsonl(args.decisions)
    catalog = json.loads(args.catalog.read_text(encoding='utf8'))['sources']
    args.output.mkdir(parents=True, exist_ok=False)
    results, statuses = [], []
    for source in catalog:
        if source.get('kind') != 'dataset':
            continue
        linked = [x for x in decisions if source['id'] in x.get('source_ids', [])]
        if not linked:
            continue
        if source.get('format') != 'parquet' or not source.get('local_path') or not source.get('id_field') or not source.get('text_fields'):
            statuses.append({'source_id': source['id'], 'status': 'adapter_not_configured'})
            continue
        path = Path(source['local_path'])
        rows = pq.read_table(path).to_pylist()
        docs = [{'doc_id': str(row[source['id_field']]), 'title': '',
                 'text': '\n'.join(str(row.get(field) or '') for field in source['text_fields'])} for row in rows]
        if len({x['doc_id'] for x in docs}) != len(docs):
            raise ValueError(f"Duplicate dataset IDs: {source['id']}")
        index = BM25Index(docs, tokenizer_mode='code')
        by_id = {str(row[source['id_field']]): row for row in rows}
        code_field = source.get('code_field')
        if args.exclude_identical_code and not code_field:
            raise ValueError(f"Code field required for duplicate comparison: {source['id']}")
        for decision in linked:
            task_id = str(decision['task_id'])
            if task_id not in failures:
                raise ValueError('Decision references unknown failure task')
            q = failures[task_id]
            text = q.get('question_text') or q.get('prompt') or ''
            prefix = source.get('query_id_prefix')
            same_source = (q.get('source_id') == source['id'] or
                           bool(prefix and q.get('query_id') == f'{prefix}{task_id}'))
            eligible = set(by_id)
            excluded = set()
            if same_source:
                excluded.add(task_id)
                if args.exclude_identical_code and task_id in by_id:
                    target = normalized_code(by_id[task_id].get(code_field))
                    if target is not None:
                        excluded.update(i for i, candidate in by_id.items() if normalized_code(candidate.get(code_field)) == target)
            eligible -= excluded
            hits = index.search(text, limit=args.top_k, eligible_ids=eligible, require_match=True)
            results.append({'task_id': task_id, 'source_id': source['id'], 'source_uri': source.get('entry_url'),
                            'split': source.get('split'), 'excluded_source_ids': sorted(excluded),
                            'hits': [{'id': h['doc_id'], 'score': float(h['score'])} for h in hits]})
        statuses.append({'source_id': source['id'], 'status': 'searched', 'rows': len(rows), 'tasks': len(linked),
                         'dataset_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    with (args.output/'matches.jsonl').open('x', encoding='utf8') as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False)+'\n')
    summary = {'sources': statuses, 'matched_tasks': sum(bool(x['hits']) for x in results),
               'exclude_identical_code': args.exclude_identical_code,
               'scope': 'BM25 dataset candidates with same-source ID and optional exact parsed-code exclusion. Semantic duplicates and execution require subsequent checks.'}
    (args.output/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
