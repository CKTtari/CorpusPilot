"""Evaluate Salesforce CodeT5+ embeddings on the existing code-search workloads."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from searchdata.code_learning import fuse_ids, metric_rows, read_split
from searchdata.runtime import configure_runtime
from searchdata.storage import read_jsonl, utc_now, write_json, write_jsonl

configure_runtime()


def load_model(model_path: Path):
    import torch
    from transformers import RobertaTokenizerFast, T5Config, T5EncoderModel

    expected='097d1bd8c5df11eb82aa5b750d208eee17d570babf94c77158279dc992c6829b'
    weights=model_path/'pytorch_model.bin'
    digest=hashlib.sha256()
    with weights.open('rb') as source:
        for chunk in iter(lambda:source.read(1024*1024),b''):
            digest.update(chunk)
    if digest.hexdigest()!=expected:
        raise ValueError('Unrecognized CodeT5+ checkpoint')
    raw=json.loads((model_path/'config.json').read_text(encoding='utf-8'))
    config=T5Config(**{k:v for k,v in raw.items() if k not in {'model_type','auto_map'}})
    model=T5EncoderModel(config)
    projection=torch.nn.Linear(config.d_model,raw['embed_dim'])
    state=torch.load(weights,map_location='cpu',weights_only=True)
    projection.load_state_dict({'weight':state.pop('proj.weight'),'bias':state.pop('proj.bias')},strict=True)
    model.load_state_dict(state,strict=True)
    tokenizer=RobertaTokenizerFast.from_pretrained(model_path,local_files_only=True)
    return tokenizer,model.to('cuda').eval(),projection.to('cuda').eval()


def encode(texts,tokenizer,model,projection,max_length=256,batch_size=16):
    import torch

    values=[]
    with torch.inference_mode():
        for start in range(0,len(texts),batch_size):
            tokens=tokenizer(texts[start:start+batch_size],padding=True,truncation=True,
                             max_length=max_length,return_tensors='pt').to('cuda')
            with torch.autocast('cuda',dtype=torch.float16):
                hidden=model(**tokens).last_hidden_state[:,0,:]
                embedding=torch.nn.functional.normalize(projection(hidden).float(),dim=-1)
            values.append(embedding.cpu().numpy())
            if start%1600==0:
                print(f'Encoded {start}/{len(texts)}',flush=True)
    return np.concatenate(values)


def run(root: Path,model_path: Path,output: Path):
    import torch

    docs,_=read_split(root,'test')
    ordered=[docs[k] for k in sorted(docs)]
    identifiers=np.array([d['doc_id'] for d in ordered])
    tokenizer,model,projection=load_model(model_path)
    vectors=encode([d['text'] for d in ordered],tokenizer,model,projection,max_length=256)
    matrices=torch.from_numpy(vectors).to('cuda')
    runs=[('primary',Path('data/benchmarks/codesearchnet-python/test/queries.jsonl'),
           Path('runs/code-distill/candidates/test-lexical.jsonl')),
          ('replication',Path('data/benchmarks/codesearchnet-python-replication/test/queries.jsonl'),
           Path('runs/code-replication/candidates/test-lexical.jsonl'))]
    summaries={}
    for name,query_path,lexical_path in runs:
        queries=list(read_jsonl(query_path))
        lexical={row['query_id']:row for row in read_jsonl(lexical_path)}
        if set(lexical)!={q['query_id'] for q in queries}:
            raise ValueError('Queries do not match the original lexical baseline')
        query_vectors=encode([q['query'] for q in queries],tokenizer,model,projection,max_length=32)
        dense,combined=[],[]
        with torch.inference_mode():
            for q,vector in zip(queries,query_vectors,strict=True):
                scores=(matrices@torch.from_numpy(vector).to('cuda')).cpu().numpy()
                ids=identifiers[np.lexsort((identifiers,-scores))[:100]].tolist()
                dense.append({**q,'ids':ids})
                combined.append({**q,'ids':fuse_ids(lexical[q['query_id']]['ids'],ids)})
        write_jsonl(output/name/'codet5-dense.jsonl',dense)
        write_jsonl(output/name/'codet5-bm25-rrf.jsonl',combined)
        summaries[name]={'codet5_dense':metric_rows(dense)[0],
                         'codet5_bm25_rrf':metric_rows(combined)[0]}
        print(name,summaries[name],flush=True)
    write_json(output/'summary.json',{'created_at':utc_now(),'model':'Salesforce/codet5p-110m-embedding',
        'revision':'d9f3a534af4252f04b10cd9f78e05037542d10f6','weights_sha256':digest_checkpoint(model_path),
        'model_loading':'Native T5 encoder and 256-d projection; weights_only=True, no downloaded executable model code.',
        'device':torch.cuda.get_device_name(),'input_lengths':{'query':32,'code':256},
        'precision':'FP16 autocast, FP32 normalized embeddings and similarity',
        'scope':'Post-hoc baseline on previously observed 200/400 test cohorts; not the official CodeXGLUE evaluation.',
        'metrics':summaries})


def digest_checkpoint(path: Path):
    assets=json.loads((path/'source.json').read_text(encoding='utf-8'))['artifacts']
    return next(a['sha256'] for a in assets if Path(a['path']).name=='pytorch_model.bin')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('data/benchmarks/codesearchnet-python'))
    parser.add_argument('--model',type=Path,default=Path('data/models/codet5p-110m-embedding'))
    parser.add_argument('--output',type=Path,default=Path('runs/code-strong-baseline'))
    args=parser.parse_args()
    run(args.root,args.model,args.output)


if __name__=='__main__':
    main()
