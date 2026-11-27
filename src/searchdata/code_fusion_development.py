"""Record validation-only comparisons for the fixed supplemental fusion."""
from __future__ import annotations

import json
from pathlib import Path

from searchdata.code_learning import fuse_ids
from searchdata.storage import read_jsonl, write_json, write_jsonl


def main():
    mode=json.loads(Path('runs/code-distill/model-choice.json').read_text(encoding='utf-8'))['method_of_record']
    out=Path('runs/code-replication/development')
    if (out/'manifest.json').exists():
        raise ValueError('Retain the existing development selection record')
    base=Path('runs/code-learning/candidates/validation-fused.jsonl')
    rows=list(read_jsonl(base))
    rankings={'rrf':str(base),'pretrained':'runs/code-learning/pretrained/validation/rankings.jsonl'}
    groups={'trained':[],'reranked_fusion':[]}
    for seed in [42,43,44]:
        path=Path(f'runs/code-distill/{mode}-{seed}/validation/rankings.jsonl')
        model={r['query_id']:r for r in read_jsonl(path)}
        if set(model)!={r['query_id'] for r in rows}:
            raise ValueError('Validation query sets differ')
        result=out/f'fusion-{seed}.jsonl'
        write_jsonl(result,({**r,'ids':fuse_ids(r['ids'],model[r['query_id']]['ids'])} for r in rows))
        rankings[f'trained_{seed}']=str(path)
        rankings[f'fusion_{seed}']=str(result)
        groups['trained'].append(f'trained_{seed}')
        groups['reranked_fusion'].append(f'fusion_{seed}')
    write_json(out/'manifest.json',{'protocol':'Post-hoc development fusion; before additional cohort scores',
        'rankings':rankings,'comparisons':[],'seed_groups':groups,
        'aggregate_baselines':['rrf','pretrained'],'aggregate_comparisons':[['trained','reranked_fusion']]})


if __name__=='__main__':
    main()
