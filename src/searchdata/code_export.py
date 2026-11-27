"""Export the paired evaluation scores without source code or query text."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from searchdata.code_learning import metric_rows
from searchdata.storage import read_jsonl, write_json, write_jsonl


def export_pairs(manifest_path: Path, output: Path):
    manifest=json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    sources={}
    for name,path in manifest['rankings'].items():
        _,rows=metric_rows(list(read_jsonl(Path(path))))
        sources[name]={r['query_id']:r for r in rows}
    names=list(sources)
    keys=set(sources[names[0]])
    if any(set(rows)!=keys for rows in sources.values()):
        raise ValueError('Cannot export unequal query sets')
    exported=[]
    for qid in sorted(keys):
        repository=sources[names[0]][qid]['repository']
        if any(sources[name][qid]['repository']!=repository for name in names):
            raise ValueError('Repository identifiers differ between rankings')
        exported.append({'query_id':qid,'repository_hash':hashlib.sha256(repository.encode()).hexdigest()[:24],
            'scores':{name:{key:sources[name][qid][key] for key in ['mrr@10','recall@1','recall@10','recall@50']}
                      for name in names}})
    write_jsonl(output,exported)
    print(f'Exported {len(exported)} paired score rows to {output}',flush=True)


def main():
    root=Path('reports')
    export_pairs(Path('runs/code-distill/test-manifest.json'),root/'code-learning-paired-2026-10-28.jsonl')
    export_pairs(Path('runs/code-replication/manifest.json'),root/'code-replication-paired-2026-10-28.jsonl')
    for source,target in [
        ('runs/code-replication/candidates/replication-protocol.json','code-replication-protocol-2026-10-28.json'),
        ('runs/code-replication/selection-audit.json','code-replication-selection-2026-10-28.json'),
        ('runs/code-replication/development/summary.json','code-fusion-development-2026-10-28.json'),
    ]:
        write_json(root/target,json.loads(Path(source).read_text(encoding='utf-8')))


if __name__=='__main__':
    main()
