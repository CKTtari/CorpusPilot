"""Code retrieval, training and bounded feedback rounds with isolated hold-outs."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np

from searchdata.runtime import configure_runtime
from searchdata.storage import read_jsonl, utc_now, write_json, write_jsonl

configure_runtime()


def read_split(root: Path, split: str):
    docs = {d['doc_id']: d for d in read_jsonl(root / split / 'corpus.jsonl')}
    queries = list(read_jsonl(root / split / 'queries.jsonl'))
    return docs, queries


def build_lexical(root: Path, split: str, output: Path, query_limit: int = 1200):
    from searchdata.retrieval import BM25Index

    docs, queries = read_split(root, split)
    queries = queries[:query_limit]
    index = BM25Index(list(docs.values()), title_weight=0, tokenizer_mode='code')
    rankings = []
    for number,q in enumerate(queries, 1):
        rankings.append({**q,'ids':[h['doc_id'] for h in index.search(q['query'],100)]})
        if number % 100 == 0:
            print(f'Lexical {split}: {number}/{len(queries)}', flush=True)
    write_jsonl(output / f'{split}-lexical.jsonl',rankings)
    write_json(output / f'{split}-lexical-source.json', {'created_at':utc_now(),'split':split,
               'queries':len(queries),'documents':len(docs),'parameters':index.parameters})


def metric_rows(rankings: list[dict]) -> tuple[dict,list[dict]]:
    rows=[]
    for row in rankings:
        ids=row['ids']
        if len(ids)!=len(set(ids)):
            raise ValueError('Repeated candidate ID')
        rank=ids.index(row['positive_id'])+1 if row['positive_id'] in ids else None
        rows.append({'query_id':row['query_id'],'repository':row['repository'],
                     'mrr@10':1/rank if rank is not None and rank<=10 else 0.,
                     'recall@1':float(rank==1),'recall@10':float(rank is not None and rank<=10),
                     'recall@50':float(rank is not None and rank<=50),
                     'recall@100':float(rank is not None and rank<=100)})
    if not rows:
        raise ValueError('Empty evaluation')
    metrics={key:float(np.mean([r[key] for r in rows])) for key in rows[0] if '@' in key}
    return {**metrics,'queries':len(rows)},rows


def encode_texts(texts, model_path: Path, device: str = 'cuda', max_length: int = 256):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    model=AutoModel.from_pretrained(model_path,local_files_only=True).to(device).eval()
    blocks=[]
    with torch.inference_mode():
        for start in range(0,len(texts),64):
            tokens=tokenizer(texts[start:start+64],padding=True,truncation=True,max_length=max_length,return_tensors='pt').to(device)
            with torch.autocast('cuda',dtype=torch.float16,enabled=device.startswith('cuda')):
                values=model(**tokens).last_hidden_state
                mask=tokens['attention_mask'].unsqueeze(-1)
                vectors=(values*mask).sum(1)/mask.sum(1).clamp(min=1)
            vectors=torch.nn.functional.normalize(vectors.float(),dim=1)
            blocks.append(vectors.cpu().numpy())
            if start % 4096 == 0:
                print(f'Encoded {start}/{len(texts)}',flush=True)
    del model
    return np.concatenate(blocks)


def fuse_ids(left, right):
    scores={}
    for ranks in [left,right]:
        for rank,did in enumerate(ranks,1):
            scores[did]=scores.get(did,0)+1/(60+rank)
    return sorted(scores,key=lambda did:(-scores[did],did))[:100]


class QwenScorer:
    def __init__(self, model_path: Path, device: str = 'cuda'):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device,self.torch=device,torch
        self.tokenizer=AutoTokenizer.from_pretrained(model_path,padding_side='left',local_files_only=True)
        self.model=AutoModelForCausalLM.from_pretrained(model_path,torch_dtype=torch.float16,
                                                      local_files_only=True).to(device).eval()
        self.yes,self.no=self.tokenizer.convert_tokens_to_ids('yes'),self.tokenizer.convert_tokens_to_ids('no')
        self.prefix=self.tokenizer.encode('<|im_start|>system\nJudge whether the code Document implements the natural language Query. Answer only yes or no.<|im_end|>\n<|im_start|>user\n',add_special_tokens=False)
        self.suffix=self.tokenizer.encode('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',add_special_tokens=False)

    def __call__(self,pairs):
        texts=['<Instruct>: Given a natural language request, retrieve the code implementation that best satisfies it.\n<Query>: '+q+'\n<Document>: '+code for q,code in pairs]
        encoded=self.tokenizer(texts,truncation=True,max_length=1024-len(self.prefix)-len(self.suffix),padding=False,add_special_tokens=False)
        tokens=self.tokenizer.pad({'input_ids':[self.prefix+x+self.suffix for x in encoded['input_ids']]},padding=True,return_tensors='pt').to(self.device)
        with self.torch.inference_mode():
            last=self.model(**tokens,logits_to_keep=1,use_cache=False).logits[:,-1,:].float()
        return (last[:,self.yes]-last[:,self.no]).cpu().tolist()


def build_dense_candidates(root: Path, split: str, output: Path, encoder: Path):
    import torch

    docs,_=read_split(root,split)
    lexical=list(read_jsonl(output/f'{split}-lexical.jsonl'))
    ordered=[docs[key] for key in sorted(docs)]
    identifiers=np.array([d['doc_id'] for d in ordered])
    vectors=encode_texts([d['text'] for d in ordered],encoder)
    query_vectors=encode_texts([q['query'] for q in lexical],encoder)
    dense,fused=[],[]
    dv=torch.from_numpy(vectors).to('cuda')
    with torch.inference_mode():
        for q,v in zip(lexical,query_vectors,strict=True):
            scores=(dv@torch.from_numpy(v).to('cuda')).cpu().numpy()
            ranking=identifiers[np.lexsort((identifiers,-scores))[:100]].tolist()
            dense.append({**q,'ids':ranking})
            fused.append({**q,'ids':fuse_ids(q['ids'],ranking)})
    write_jsonl(output/f'{split}-dense.jsonl',dense)
    write_jsonl(output/f'{split}-fused.jsonl',fused)
    summary={name:metric_rows(rows)[0] for name,rows in [('lexical',lexical),('dense',dense),('fused',fused)]}
    write_json(output/f'{split}-retrieval-summary.json',summary)
    print(summary,flush=True)


def paired_inputs(tokenizer, queries: list[str], codes: list[str], device: str,
                  max_length: int = 512, fixed_padding: bool = False):
    # Query has a dedicated budget; documentation is removed from candidate code.
    shortened=[]
    for query in queries:
        ids=tokenizer.encode(query,add_special_tokens=False,verbose=False)
        if len(ids)>96:
            ids=ids[:64]+ids[-32:]
        shortened.append(tokenizer.decode(ids,skip_special_tokens=True))
    return tokenizer(shortened,codes,padding='max_length' if fixed_padding else True,truncation='only_second',max_length=max_length,
                     return_tensors='pt').to(device)


def rerank(root: Path, split: str, candidates: Path, model_path: Path, output: Path,
           depth: int = 50, device: str = 'cuda', batch_size: int = 16):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not 10<=depth<=100:
        raise ValueError('Rerank depth must be 10..100')
    docs,_=read_split(root,split)
    inputs=list(read_jsonl(candidates))
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(model_path,local_files_only=True).to(device).eval()
    rows=[]
    for number,q in enumerate(inputs,1):
        ids=q['ids'][:depth]
        logits=[]
        with torch.inference_mode():
            for start in range(0,len(ids),batch_size):
                chosen=ids[start:start+batch_size]
                tokens=paired_inputs(tokenizer,[q['query']]*len(chosen),[docs[d]['text'] for d in chosen],device)
                with torch.autocast('cuda',dtype=torch.float16,enabled=device.startswith('cuda')):
                    logits.extend(model(**tokens).logits.float().flatten().cpu().tolist())
        scores=dict(zip(ids,logits,strict=True))
        positive_score=scores.get(q['positive_id'])
        if split=='train' and positive_score is None:
            # Training may score its released positive; evaluation candidate lists never change.
            with torch.inference_mode():
                tokens=paired_inputs(tokenizer,[q['query']],[docs[q['positive_id']]['text']],device)
                with torch.autocast('cuda',dtype=torch.float16,enabled=device.startswith('cuda')):
                    positive_score=float(model(**tokens).logits.float().flatten()[0])
        ranking=sorted(ids,key=lambda d:(-scores[d],d))+q['ids'][depth:]
        rows.append({**q,'ids':ranking,'rerank_scores':scores,'training_positive_score':positive_score if split=='train' else None})
        if number%25==0:
            print(f'Rerank {split} {number}/{len(inputs)}',flush=True)
    metrics,per_query=metric_rows(rows)
    write_jsonl(output/'rankings.jsonl',rows)
    write_jsonl(output/'per_query.jsonl',per_query)
    write_json(output/'summary.json',{'created_at':utc_now(),'split':split,'metrics':metrics,
               'model':str(model_path),'depth':depth,'max_length':512,'query_budget':96,
               'device':device,'labels':'Released function association; unjudged equivalents may exist.',
               'selection':'No positive documents inserted into candidate lists; original pool preserved.'})
    print(metrics,flush=True)
    del model
    gc.collect()
    return rows


def rerank_qwen(root: Path, split: str, candidates: Path, model_path: Path, output: Path,
                 depth: int = 50, device: str = 'cuda'):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    docs,_=read_split(root,split)
    inputs=list(read_jsonl(candidates))
    tokenizer=AutoTokenizer.from_pretrained(model_path,padding_side='left',local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(model_path,torch_dtype=torch.float16,
                                              local_files_only=True).to(device).eval()
    yes,no=tokenizer.convert_tokens_to_ids('yes'),tokenizer.convert_tokens_to_ids('no')
    prefix=tokenizer.encode('<|im_start|>system\nJudge whether the code Document implements the natural language Query. Answer only yes or no.<|im_end|>\n<|im_start|>user\n',add_special_tokens=False)
    suffix=tokenizer.encode('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',add_special_tokens=False)
    rows=[]
    for number,q in enumerate(inputs,1):
        ids=q['ids'][:depth]
        logits=[]
        with torch.inference_mode():
            for start in range(0,len(ids),4):
                chosen=ids[start:start+4]
                texts=['<Instruct>: Given a natural language request, retrieve the code implementation that best satisfies it.\n<Query>: '+q['query']+'\n<Document>: '+docs[d]['text'] for d in chosen]
                encoded=tokenizer(texts,truncation=True,max_length=1024-len(prefix)-len(suffix),padding=False,add_special_tokens=False)
                tokens=tokenizer.pad({'input_ids':[prefix+x+suffix for x in encoded['input_ids']]},padding=True,return_tensors='pt').to(device)
                last=model(**tokens,logits_to_keep=1,use_cache=False).logits[:,-1,:].float()
                logits.extend((last[:,yes]-last[:,no]).cpu().tolist())
        scores=dict(zip(ids,logits,strict=True))
        ranking=sorted(ids,key=lambda d:(-scores[d],d))+q['ids'][depth:]
        rows.append({**q,'ids':ranking})
        if number%25==0:
            print(f'Qwen {split}: {number}/{len(inputs)}',flush=True)
    metrics,per_query=metric_rows(rows)
    write_jsonl(output/'rankings.jsonl',rows)
    write_jsonl(output/'per_query.jsonl',per_query)
    write_json(output/'summary.json',{'created_at':utc_now(),'split':split,'metrics':metrics,
               'model':'Qwen3-Reranker-0.6B','max_length':1024,'depth':depth,
               'inference':'Official yes/no logit scoring; no task-specific training in this project.'})
    print(metrics,flush=True)


def audit_pairs_qwen(input_path: Path, model_path: Path, output: Path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pairs=list(read_jsonl(input_path))
    tokenizer=AutoTokenizer.from_pretrained(model_path,padding_side='left',local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(model_path,torch_dtype=torch.float16,
                                              local_files_only=True).to('cuda').eval()
    yes,no=tokenizer.convert_tokens_to_ids('yes'),tokenizer.convert_tokens_to_ids('no')
    prefix=tokenizer.encode('<|im_start|>system\nJudge whether the code Document implements the natural language Query. Answer only yes or no.<|im_end|>\n<|im_start|>user\n',add_special_tokens=False)
    suffix=tokenizer.encode('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',add_special_tokens=False)
    records=[]
    for start in range(0,len(pairs),2):
        batch=pairs[start:start+2]
        texts=['<Instruct>: Given a natural language request, retrieve the code implementation that best satisfies it.\n<Query>: '+p['query']+'\n<Document>: '+p[side]['text'] for p in batch for side in ['positive','negative']]
        encoded=tokenizer(texts,truncation=True,max_length=1024-len(prefix)-len(suffix),padding=False,add_special_tokens=False)
        tokens=tokenizer.pad({'input_ids':[prefix+x+suffix for x in encoded['input_ids']]},padding=True,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            last=model(**tokens,logits_to_keep=1,use_cache=False).logits[:,-1,:].float()
            values=(last[:,yes]-last[:,no]).cpu().tolist()
        for index,pair in enumerate(batch):
            records.append({'pair_id':pair['pair_id'],'positive_score':values[2*index],
                            'negative_score':values[2*index+1],'strong_margin':values[2*index]-values[2*index+1]})
        if start%50==0:
            print(f'Independent model agreement {start}/{len(pairs)}',flush=True)
    by_id={r['pair_id']:r for r in records}
    accepted=[{**p,'strong_margin':by_id[p['pair_id']]['strong_margin'],
               'label_source':'released_positive_api_qwen_agreement_negative'}
              for p in pairs if by_id[p['pair_id']]['strong_margin']>0]
    write_jsonl(output/'qwen_audit.jsonl',records)
    write_jsonl(output/'quality_pairs.jsonl',accepted)
    summary={'created_at':utc_now(),'api_verified_pairs':len(pairs),'cross_model_agreement_pairs':len(accepted),
             'excluded_disagreements':len(pairs)-len(accepted),
             'student_misorders_retained':sum(p['initial_margin']<0 for p in accepted),
             'scope':'Two-model agreement is a conservative weak-label filter, not human correctness.'}
    write_json(output/'quality_summary.json',summary)
    print(summary,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['lexical','dense','rerank','qwen','audit'])
    parser.add_argument('--root',type=Path,default=Path('data/benchmarks/codesearchnet-python'))
    parser.add_argument('--split',choices=['train','validation','test'],default='validation')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--model',type=Path)
    parser.add_argument('--candidates',type=Path)
    parser.add_argument('--query-limit',type=int,default=1200)
    args=parser.parse_args()
    if args.action=='lexical':
        build_lexical(args.root,args.split,args.output,args.query_limit)
    elif args.action=='dense':
        build_dense_candidates(args.root,args.split,args.output,args.model)
    elif args.action=='rerank':
        rerank(args.root,args.split,args.candidates,args.model,args.output)
    elif args.action=='qwen':
        rerank_qwen(args.root,args.split,args.candidates,args.model,args.output)
    else:
        audit_pairs_qwen(args.candidates,args.model,args.output)


if __name__=='__main__':
    main()
