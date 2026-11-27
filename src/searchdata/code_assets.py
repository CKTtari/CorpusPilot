"""Fetch only the pinned model files needed for the code-learning workload."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from searchdata.artifacts import fetch_artifact
from searchdata.code_protocol import digest
from searchdata.runtime import configure_runtime
from searchdata.storage import write_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',type=Path,default=Path('configs/code-assets.json'))
    parser.add_argument('--model',choices=['student','encoder','qwen','all'],default='all')
    args=parser.parse_args()
    configure_runtime()
    manifest=json.loads(args.manifest.read_text(encoding='utf-8'))
    for name,model in manifest.items():
        if args.model not in {'all',name}:
            continue
        target=Path(model['target'])
        artifacts=[]
        for item in model['files']:
            path=target/item['name']
            artifact=fetch_artifact(item['url'],path,item['bytes'],max_bytes=max(200_000_000,item['bytes']+1_000_000))
            if digest(path)!=item['sha256']:
                raise ValueError(f'Checksum mismatch; file retained: {path}')
            artifacts.append(artifact|{'sha256':item['sha256']})
        write_json(target/'source.json',{'model_id':model['model_id'],'revision':model['revision'],'artifacts':artifacts})
        print(f'Pinned {name}: {target}',flush=True)


if __name__=='__main__':
    main()
