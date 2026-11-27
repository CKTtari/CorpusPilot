"""Paired repository-bootstrap estimates, with training seeds reported separately."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from searchdata.code_learning import metric_rows
from searchdata.storage import read_jsonl, utc_now, write_json


def align(rows):
    result={r['query_id']:r for r in rows}
    if len(result)!=len(rows):
        raise ValueError('Repeated evaluation query')
    return result


def verify_rerank_pool(reference, candidate, depth):
    """Require a reranker to permute only the requested prefix of each ranking."""
    left, right = align(reference), align(candidate)
    if not left or left.keys() != right.keys() or depth < 1:
        raise ValueError('Invalid fixed-pool comparison')
    for key, baseline in left.items():
        row = right[key]
        if any(baseline[field] != row[field] for field in ('query', 'repository', 'positive_id')):
            raise ValueError(f'Query metadata changed: {key}')
        if (set(baseline['ids'][:depth]) != set(row['ids'][:depth]) or
                baseline['ids'][depth:] != row['ids'][depth:]):
            raise ValueError(f'Candidate pool changed: {key}')


def paired_comparison(baseline, candidate, bootstrap=20000):
    left,right=align(baseline),align(candidate)
    if left.keys()!=right.keys():
        raise ValueError('Comparison must use identical queries')
    keys=sorted(left)
    if any(left[k]['repository']!=right[k]['repository'] for k in keys):
        raise ValueError('Repository identifiers differ')
    groups=sorted({left[k]['repository'] for k in keys})
    group_index={repo:i for i,repo in enumerate(groups)}
    counts=np.zeros(len(groups))
    sums=np.zeros((len(groups),2))
    delta=[]
    for key in keys:
        d=[right[key][m]-left[key][m] for m in ['mrr@10','recall@1']]
        delta.append(d)
        idx=group_index[left[key]['repository']]
        counts[idx]+=1
        sums[idx]+=d
    delta=np.asarray(delta)
    rng=np.random.default_rng(9173)
    intervals=[]
    for _ in range(0,bootstrap,500):
        chosen=rng.integers(0,len(groups),(min(500,bootstrap-len(intervals)*500),len(groups)))
        intervals.append(sums[chosen].sum(1)/counts[chosen].sum(1)[:,None])
    bounds=np.quantile(np.concatenate(intervals),[.025,.975],axis=0)
    return {'queries':len(keys),'query_repositories':len(groups),
            'delta_mrr@10':float(delta[:,0].mean()),'delta_recall@1':float(delta[:,1].mean()),
            'mrr_difference_95ci':bounds[:,0].tolist(),'recall1_difference_95ci':bounds[:,1].tolist(),
            'mrr_improved':int((delta[:,0]>1e-8).sum()),'mrr_regressed':int((delta[:,0]<-1e-8).sum()),
            'queries_with_positive_top1_delta':int((delta[:,1]>1e-8).sum()),
            'queries_with_negative_top1_delta':int((delta[:,1]<-1e-8).sum()),
            'interval_scope':'Paired repository-cluster bootstrap; conditions on the trained models, not seed resampling.'}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    manifest=json.loads(args.manifest.read_text(encoding='utf-8-sig'))
    all_rows={}
    summaries={}
    fixed_pool = manifest.get('fixed_pool')
    reference = list(read_jsonl(Path(manifest['rankings'][fixed_pool['baseline']]))) if fixed_pool else None
    for name,path in manifest['rankings'].items():
        rankings = list(read_jsonl(Path(path)))
        if fixed_pool:
            verify_rerank_pool(reference, rankings, fixed_pool['depth'])
        metrics,rows=metric_rows(rankings)
        all_rows[name]=rows
        summaries[name]=metrics
    comparisons={}
    for baseline,candidate in manifest['comparisons']:
        comparisons[f'{candidate}_vs_{baseline}']=paired_comparison(all_rows[baseline],all_rows[candidate])
    aggregates={}
    for name,members in manifest.get('seed_groups',{}).items():
        mapped=[align(all_rows[m]) for m in members]
        if any(m.keys()!=mapped[0].keys() for m in mapped):
            raise ValueError('Seed evaluation queries differ')
        averaged=[{'query_id':k,'repository':mapped[0][k]['repository'],
                   **{metric:float(np.mean([m[k][metric] for m in mapped])) for metric in ['mrr@10','recall@1']}}
                  for k in sorted(mapped[0])]
        aggregates[name]={'members':members,
            'mean':{metric:float(np.mean([summaries[m][metric] for m in members])) for metric in ['mrr@10','recall@1','recall@10']},
            'sample_std':{metric:float(np.std([summaries[m][metric] for m in members],ddof=1)) if len(members)>1 else None for metric in ['mrr@10','recall@1','recall@10']},
            'vs_baselines':{b:paired_comparison(all_rows[b],averaged) for b in manifest.get('aggregate_baselines',[])}}
        all_rows[name]=averaged
    for baseline,candidate in manifest.get('aggregate_comparisons',[]):
        comparisons[f'{candidate}_vs_{baseline}']=paired_comparison(all_rows[baseline],all_rows[candidate])
    write_json(args.output,{'created_at':utc_now(),'protocol':manifest.get('protocol'),
        **({'fixed_pool': fixed_pool} if fixed_pool else {}),
        'metrics':summaries,'seed_aggregates':aggregates,'comparisons':comparisons})


if __name__=='__main__':
    main()
