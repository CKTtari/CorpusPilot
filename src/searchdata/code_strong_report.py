"""Create matched-query comparisons with the post-hoc code-specific baseline."""
from __future__ import annotations

from pathlib import Path

from searchdata.storage import write_json


def main():
    strong=Path('runs/code-strong-baseline')
    primary={'codet5':str(strong/'primary/codet5-dense.jsonl'),
             'codet5_rrf':str(strong/'primary/codet5-bm25-rrf.jsonl'),
             'rrf':'runs/code-distill/candidates/test-fused.jsonl',
             'pretrained':'runs/code-distill/pretrained/test/rankings.jsonl',
             'qwen':'runs/code-distill/qwen/test/rankings.jsonl',
             'codet5_qwen':str(strong/'qwen-on-codet5-primary/rankings.jsonl')}
    primary_manifest={'protocol':'Post-hoc same-query strong baseline; not official CodeXGLUE',
        'rankings':primary,'comparisons':[['rrf','codet5'],['codet5','codet5_rrf'],
                                          ['codet5','qwen'],['codet5','codet5_qwen'],
                                          ['qwen','codet5_qwen']]}
    write_json(strong/'primary/manifest.json',primary_manifest)
    replicate={'codet5':str(strong/'replication/codet5-dense.jsonl'),
        'codet5_rrf':str(strong/'replication/codet5-bm25-rrf.jsonl'),
        'rrf':'runs/code-replication/candidates/test-fused.jsonl',
        'pretrained':'runs/code-replication/pretrained/test/rankings.jsonl'}
    groups={'old_system':[],'trained':[]}
    comparisons=[['rrf','codet5'],['codet5','codet5_rrf']]
    for seed in [42,43,44]:
        for name,path in [('old_system',f'runs/code-replication/hardtarget-fused-{seed}/test/rankings.jsonl'),
                          ('trained',f'runs/code-replication/hardtarget-{seed}/test/rankings.jsonl')]:
            key=f'{name}_{seed}'
            replicate[key]=path
            groups[name].append(key)
            comparisons.append(['codet5',key])
    manifest={'protocol':'Post-hoc same-query strong baseline; repeated candidate corpus, not official CodeXGLUE',
        'rankings':replicate,'comparisons':comparisons,'seed_groups':groups,
        'aggregate_baselines':['rrf','pretrained','codet5']}
    write_json(strong/'replication/manifest.json',manifest)


if __name__=='__main__':
    main()
