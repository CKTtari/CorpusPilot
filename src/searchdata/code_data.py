"""Repository-disjoint source-code retrieval data; query docstrings stay out of code."""
from __future__ import annotations

import argparse
import ast
import hashlib
import heapq
import textwrap
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from searchdata.storage import utc_now, write_json, write_jsonl

REVISION = "bd0cf261e357a3eb5c8fba490d23ec1a1cd59555"


def fetch_code_data(root: Path) -> dict:
    from searchdata.artifacts import fetch_artifact
    from searchdata.runtime import configure_runtime

    configure_runtime()
    inputs=[]
    for split,size in [('train',521785752),('validation',30742555),('test',28744352)]:
        url=f'https://huggingface.co/datasets/code-search-net/code_search_net/resolve/{REVISION}/python/{split}-00000-of-00001.parquet'
        path=root/'upstream'/f'{split}.parquet'
        artifact=fetch_artifact(url,path,size,max_bytes=550_000_000)
        digest=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):
                digest.update(block)
        artifact['sha256']=digest.hexdigest()
        inputs.append(artifact)
    report={'dataset':'code-search-net/code_search_net','revision':REVISION,'inputs':inputs,
            'license':'Original repository licenses apply; code is downloaded for local experiments, not redistributed.'}
    write_json(root/'source.json',report)
    return report


class RemoveDocstrings(ast.NodeTransformer):
    def clean(self, node):
        self.generic_visit(node)
        if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
            node.body = node.body[1:] or [ast.Pass()]
        return node

    visit_Module = clean
    visit_FunctionDef = clean
    visit_AsyncFunctionDef = clean
    visit_ClassDef = clean


def clean_function(source: str) -> str:
    tree = ast.parse(textwrap.dedent(source))
    tree = RemoveDocstrings().visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def convert_row(row: dict) -> dict:
    query = " ".join(row['func_documentation_string'].split())
    code = clean_function(row['func_code_string'])
    if not 20 <= len(query) <= 1200 or not 80 <= len(code) <= 6000:
        raise ValueError('Outside fixed query/code length range')
    if query.casefold() in code.casefold():
        raise ValueError('Query documentation remains verbatim in code')
    url = row['func_code_url']
    return {'doc_id': hashlib.sha256(url.encode()).hexdigest()[:24], 'title': '', 'text': code,
            'query': query, 'source_url': url, 'repository': row['repository_name'],
            'parent_doc_id': row['repository_name'],
            'code_hash': hashlib.sha256(code.encode()).hexdigest(),
            'query_hash': hashlib.sha256(query.casefold().encode()).hexdigest(),
            'upstream_revision': REVISION}


def prepare_code_data(root: Path, train_limit: int = 10000, eval_queries: int = 200) -> dict:
    if train_limit < 100 or eval_queries < 20:
        raise ValueError('Data budget too small for the planned experiment')
    upstream = root / 'upstream'
    repository_sets = {}
    for split in ['train', 'validation', 'test']:
        repository_sets[split] = set(pq.read_table(upstream / f'{split}.parquet', columns=['repository_name'])['repository_name'].to_pylist())
    # The release's split is retained; additionally enforce repository isolation.
    blocked = repository_sets['validation'] | repository_sets['test']
    heap, filtered = [], Counter()
    train_repositories = set()
    for batch in pq.ParquetFile(upstream / 'train.parquet').iter_batches(batch_size=1024):
        for row in batch.to_pylist():
            if row['repository_name'] in blocked:
                filtered['cross_split_repository'] += 1
                continue
            try:
                doc = convert_row(row)
            except (SyntaxError, ValueError, RecursionError):
                filtered['invalid_or_outside_range'] += 1
                continue
            key = int(doc['doc_id'], 16)
            entry = (-key, doc['doc_id'], doc)
            if len(heap) < train_limit:
                heapq.heappush(heap, entry)
            elif key < -heap[0][0]:
                heapq.heapreplace(heap, entry)
    training = [entry[2] for entry in sorted(heap, key=lambda x:x[1])]
    if len(training) < 100:
        raise ValueError('Insufficient independent training data after repository filtering')
    occupied_code, occupied_query = set(), set()
    splits, stats = {}, {}
    # Hold-out validation/test fingerprints take precedence over training.
    heldout = {}
    for split in ['validation', 'test']:
        docs, seen, query_seen = [], set(), set()
        for batch in pq.ParquetFile(upstream / f'{split}.parquet').iter_batches(batch_size=1024):
            for row in batch.to_pylist():
                try:
                    doc = convert_row(row)
                except (SyntaxError, ValueError, RecursionError):
                    continue
                if doc['code_hash'] in seen or doc['code_hash'] in occupied_code:
                    continue
                if split == 'test' and doc['repository'] in repository_sets['validation']:
                    continue
                seen.add(doc['code_hash'])
                docs.append(doc)
        # Query subset selected solely by immutable ID, never model difficulty.
        candidates = []
        for doc in sorted(docs, key=lambda d:d['doc_id']):
            if doc['query_hash'] not in query_seen and doc['query_hash'] not in occupied_query:
                candidates.append(doc)
                query_seen.add(doc['query_hash'])
        queries = candidates[:eval_queries]
        heldout[split] = (docs, queries)
        occupied_code.update(seen)
        occupied_query.update(doc['query_hash'] for doc in docs)
    unique_train, train_codes, train_queries = [], set(), set()
    for doc in training:
        if doc['code_hash'] in occupied_code or doc['query_hash'] in occupied_query or doc['code_hash'] in train_codes or doc['query_hash'] in train_queries:
            filtered['duplicate_or_holdout_overlap'] += 1
            continue
        unique_train.append(doc)
        train_codes.add(doc['code_hash'])
        train_queries.add(doc['query_hash'])
        train_repositories.add(doc['repository'])
    splits['train'] = (unique_train, unique_train)
    splits.update(heldout)
    for split,(docs,queries) in splits.items():
        write_jsonl(root / split / 'corpus.jsonl', docs)
        write_jsonl(root / split / 'queries.jsonl', ({'query_id':d['doc_id'],'query':d['query'],'positive_id':d['doc_id'],'repository':d['repository']} for d in queries))
        stats[split] = {'documents':len(docs),'queries':len(queries),'repositories':len({d['repository'] for d in docs})}
    report = {'created_at':utc_now(),'dataset':'CodeSearchNet Python adapted retrieval workload',
              'revision':REVISION, 'splits':stats, 'training_filters':dict(filtered),
              'preprocessing':'Python AST removes docstrings and comments; code is never executed. Function identifiers retained for strong lexical baselines.',
              'labels':'Released docstring-function association, not human multi-relevance judgments.',
              'test_policy':'Queries selected by ID before scoring. Test is sealed during development.',
              'license':'Original repository licenses apply; no raw code redistribution in this project.'}
    write_json(root / 'prepared.json',report)
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['fetch','prepare'])
    parser.add_argument('--root',type=Path,default=Path('data/benchmarks/codesearchnet-python'))
    args=parser.parse_args()
    if args.action=='fetch':
        result=fetch_code_data(args.root)
    else:
        result=prepare_code_data(args.root)
    print(result)


if __name__=='__main__':
    main()
