"""Post-hoc replication on new query repositories, fixed before its scores are read."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from searchdata.code_learning import fuse_ids
from searchdata.code_protocol import digest
from searchdata.storage import read_jsonl, utc_now, write_json, write_jsonl


def prepare(root: Path, output: Path, candidates: Path, count=400):
    corpus=root/'test/corpus.jsonl'
    primary_queries=root/'test/queries.jsonl'
    protocol=candidates/'replication-protocol.json'
    if protocol.exists():
        raise ValueError('Replication already fixed; preserve its original protocol')
    primary=list(read_jsonl(primary_queries))
    excluded_repos={q['repository'] for q in primary}
    docs=sorted(read_jsonl(corpus),key=lambda d:d['doc_id'])
    seen=set()
    selected=[]
    for doc in docs:
        if doc['repository'] in excluded_repos or doc['query_hash'] in seen:
            continue
        seen.add(doc['query_hash'])
        selected.append({'query_id':doc['doc_id'],'query':doc['query'],
                         'positive_id':doc['doc_id'],'repository':doc['repository']})
        if len(selected)==count:
            break
    if len(selected)!=count:
        raise ValueError('Not enough queries from new repositories')
    target=output/'test/corpus.jsonl'
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if digest(target)!=digest(corpus):
            raise ValueError('Existing replication corpus differs')
    else:
        shutil.copy2(corpus,target)
    query_path=output/'test/queries.jsonl'
    if query_path.exists():
        raise ValueError('Replication queries already exist; do not select them again')
    write_jsonl(query_path,selected)
    choice=json.loads(Path('runs/code-distill/model-choice.json').read_text(encoding='utf-8'))
    mode=choice['method_of_record']
    prefix='code-hardtarget' if mode=='hardtarget' else f'code-distill-{mode}'
    model_files=[Path(f'data/models/{prefix}-{seed}/final/model.safetensors') for seed in [42,43,44]]
    frozen={'frozen_at':utc_now(),'selection_stage':'Post-hoc follow-up after primary-test baseline and some model results were visible; before replication scores.',
        'queries':len(selected),'query_repositories':len({q['repository'] for q in selected}),
        'primary_query_repositories_excluded':len(excluded_repos),
        'sampling':'First stable-hash IDs from previously unused primary-query repositories; no replication model score was used.',
        'data_boundary':'Query repositories are disjoint from primary queries and training; the candidate corpus is shared with the primary test.',
        'method':mode,'method_choice':'Pre-existing selection by development mean; three seeds retained.',
        'fusion':'Equal RRF k=60 of original hybrid ranking and trained reranking, no weights tuned on replication.',
        'baselines':['code BM25','dense MiniLM','equal RRF','untrained same-size reranker','trained reranker'],
        'strong_teacher':'Qwen strong baseline evaluated on the original test; not repeated in this additional cohort.',
        'hashes':{str(p):digest(p) for p in [corpus,primary_queries,query_path,*model_files,
                                              Path('src/searchdata/code_replication.py')]}}
    write_json(protocol,frozen)
    print({'queries':count,'query_repositories':frozen['query_repositories'],'model':mode},flush=True)


def build_fusion(candidates: Path,mode: str,seed: int,output: Path):
    source=list(read_jsonl(candidates/'test-fused.jsonl'))
    rankings=list(read_jsonl(output/f'{mode}-{seed}/test/rankings.jsonl'))
    lookup={r['query_id']:r for r in rankings}
    if len(lookup)!=len(rankings) or set(lookup)!={q['query_id'] for q in source}:
        raise ValueError('Fusion requires exactly matching query sets')
    rows=[{**q,'ids':fuse_ids(q['ids'],lookup[q['query_id']]['ids'])} for q in source]
    write_jsonl(output/f'{mode}-fused-{seed}/test/rankings.jsonl',rows)


def manifest(output: Path, candidates: Path):
    protocol=json.loads((candidates/'replication-protocol.json').read_text(encoding='utf-8'))
    for filename,sha in protocol['hashes'].items():
        if digest(Path(filename))!=sha:
            raise ValueError(f'Replication input changed after freezing: {filename}')
    mode=protocol['method']
    rankings={name:str(candidates/f'test-{name}.jsonl') for name in ['lexical','dense','fused']}
    rankings['pretrained']=str(output/'pretrained/test/rankings.jsonl')
    groups={}
    comparisons=[]
    for group,label in [(mode,'trained'),(mode+'-fused','reranked_fusion')]:
        members=[]
        for seed in [42,43,44]:
            name=f'{label}_{seed}'
            rankings[name]=str(output/f'{group}-{seed}/test/rankings.jsonl')
            comparisons.extend([['pretrained',name],['fused',name]])
            members.append(name)
        groups[label]=members
    manifest_path=output/'manifest.json'
    if manifest_path.exists():
        raise ValueError('Retain the existing replication report manifest')
    write_json(manifest_path,{'protocol':str(candidates/'replication-protocol.json'),'rankings':rankings,
        'comparisons':comparisons,'seed_groups':groups,'aggregate_baselines':['pretrained','fused'],
        'aggregate_comparisons':[['trained','reranked_fusion']]})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','fuse','manifest'])
    parser.add_argument('--root',type=Path,default=Path('data/benchmarks/codesearchnet-python'))
    parser.add_argument('--output-root',type=Path,default=Path('data/benchmarks/codesearchnet-python-replication'))
    parser.add_argument('--output',type=Path,default=Path('runs/code-replication'))
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--mode',default='hardtarget')
    args=parser.parse_args()
    candidates=args.output/'candidates'
    if args.action=='prepare':
        prepare(args.root,args.output_root,candidates)
    elif args.action=='fuse':
        build_fusion(candidates,args.mode,args.seed,args.output)
    else:
        manifest(args.output,candidates)


if __name__=='__main__':
    main()
