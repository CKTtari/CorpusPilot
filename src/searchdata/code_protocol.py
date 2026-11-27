"""Freeze the learning configuration before opening the final test scores."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from searchdata.storage import utc_now, write_json


def digest(path: Path):
    result=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            result.update(block)
    return result.hexdigest()


def freeze(path: Path):
    if path.exists():
        raise ValueError('Protocol already frozen; do not overwrite it')
    files=['src/searchdata/code_distillation.py','src/searchdata/code_learning.py',
           'data/benchmarks/codesearchnet-python/prepared.json',
           'data/benchmarks/codesearchnet-python/test/corpus.jsonl',
           'data/benchmarks/codesearchnet-python/test/queries.jsonl',
           'runs/code-distill/labels/pool.jsonl']
    report={'frozen_at':utc_now(),'test_scores_opened':False,
            'seeds':[42,43,44],'modes':['static','hard','feedback'],
            'primary':'Three-seed static distillation vs same pretrained MiniLM; RRF is a second practical baseline.',
            'secondary':'Feedback vs both matched-budget static and one-shot hard distillation; no best-seed selection.',
            'teacher':'Qwen3-Reranker-0.6B, frozen, 1024 tokens; never used as evaluation truth.',
            'steps':480,'batch_size':4,'candidates_per_train_query':4,'selected_train_queries':1024,
            'temperature':2.,'learning_rate':2e-5,'student_max_length':512,'query_budget':96,
            'evaluation_depth':50,'validation_queries':200,'test_queries':200,
            'hashes':{name:digest(Path(name)) for name in files},
            'limitations':['Released function associations are proxy relevance.',
                           'Public benchmark may have been exposed during pretraining.',
                           'Repository-disjoint local training; near-clones not exhaustively removed.',
                           'This adapted 200-query workload is not an official leaderboard score.']}
    write_json(path,report)
    print(f'Frozen protocol: {path}')


def verify(path: Path):
    protocol=json.loads(path.read_text(encoding='utf-8'))
    mismatches=[name for name,value in protocol['hashes'].items() if digest(Path(name))!=value]
    if mismatches:
        raise ValueError(f'Frozen files changed: {mismatches}')
    print('Frozen learning code, label pool and hold-out files verified')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['freeze','verify'])
    parser.add_argument('--protocol',type=Path,default=Path('configs/code-learning-protocol.json'))
    args=parser.parse_args()
    (freeze if args.action=='freeze' else verify)(args.protocol)


if __name__=='__main__':
    main()
