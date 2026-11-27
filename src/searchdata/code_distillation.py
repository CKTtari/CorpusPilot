"""Train-only listwise distillation and bounded feedback selection."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from searchdata.code_learning import QwenScorer, paired_inputs, read_split
from searchdata.storage import read_jsonl, utc_now, write_json, write_jsonl


def distribution(scores, temperature=2.):
    values=np.asarray(scores,dtype=np.float64)/temperature
    values=np.exp(values-values.max(axis=-1,keepdims=True))
    return values/values.sum(axis=-1,keepdims=True)


def disagreement(teacher, student):
    p=distribution(teacher)
    q=distribution(student)
    return np.sum(p*(np.log(p.clip(1e-12))-np.log(q.clip(1e-12))),axis=-1)


def training_lists(root: Path, candidates: Path):
    docs,_=read_split(root,'train')
    rankings={name:list(read_jsonl(candidates/f'train-{name}.jsonl')) for name in ['fused','lexical','dense']}
    lookups={name:{q['query_id']:q for q in rows} for name,rows in rankings.items()}
    rows=[]
    for q in rankings['fused']:
        chosen=[q['positive_id']]
        for name in ['lexical','dense','fused']:
            for did in lookups[name][q['query_id']]['ids']:
                if did not in chosen:
                    chosen.append(did)
                    break
        for did in q['ids']:
            if len(chosen)==4:
                break
            if did not in chosen:
                chosen.append(did)
        if len(chosen)!=4:
            raise ValueError('Need four distinct training candidates')
        rows.append({k:q[k] for k in ['query_id','query','repository','positive_id']} | {
            'candidate_ids':chosen,'split':'train'})
    return docs,rows


def score_student(model,tokenizer,rows,docs,fixed=False):
    import torch

    queries=[r['query'] for r in rows for _ in r['candidate_ids']]
    codes=[docs[did]['text'] for r in rows for did in r['candidate_ids']]
    encoded=paired_inputs(tokenizer,queries,codes,'cuda',fixed_padding=fixed)
    with torch.autocast('cuda',dtype=torch.float16):
        scores=model(**encoded).logits.float().reshape(len(rows),4)
    return scores,int(encoded['attention_mask'].sum())


def prepare(root: Path,candidates: Path,teacher_path: Path,initial: Path,output: Path):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    docs,rows=training_lists(root,candidates)
    output.mkdir(parents=True,exist_ok=True)
    cache=output/'teacher_scores.jsonl'
    previous={r['query_id']:r for r in read_jsonl(cache)} if cache.exists() else {}
    scorer=QwenScorer(teacher_path)
    with cache.open('a',encoding='utf-8') as handle:
        for number,row in enumerate(rows,1):
            if row['query_id'] in previous:
                continue
            scores=scorer([(row['query'],docs[did]['text']) for did in row['candidate_ids']])
            record={**row,'teacher_scores':scores}
            handle.write(json.dumps(record,ensure_ascii=False)+'\n')
            handle.flush()
            if number%100==0:
                print(f'Teacher lists {number}/{len(rows)}',flush=True)
    del scorer
    gc.collect()
    scored=list(read_jsonl(cache))
    # Quality filtering is restricted to training. Evaluation queries are never filtered.
    accepted=[r for r in scored if int(np.argmax(r['teacher_scores']))==0]
    tokenizer=AutoTokenizer.from_pretrained(initial,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(initial,local_files_only=True).to('cuda').eval()
    pool=[]
    with torch.inference_mode():
        for start in range(0,len(accepted),4):
            batch=accepted[start:start+4]
            scores,_=score_student(model,tokenizer,batch,docs)
            for r,s in zip(batch,scores.cpu().tolist(),strict=True):
                pool.append({**r,'initial_scores':s,'initial_kl':float(disagreement(r['teacher_scores'],s))})
    write_jsonl(output/'pool.jsonl',pool)
    write_json(output/'summary.json',{'created_at':utc_now(),'queries_scored':len(scored),
        'pairs_scored':4*len(scored),'teacher_top_agrees_with_released_positive':len(pool),
        'temperature':2.,'weak_labels':'Teacher scores; source function association is proxy supervision, not human relevance.',
        'evaluation_filtering':False,'teacher_model':str(teacher_path)})
    print(f'Prepared {len(pool)} accepted train lists out of {len(scored)}',flush=True)


def train(root: Path,pool_path: Path,initial: Path,output: Path,mode: str,seed: int,
          steps: int=480,query_count: int=1024,batch_size: int=4):
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if output.exists():
        raise ValueError('Use a new output directory; existing checkpoints are retained')
    pool=list(read_jsonl(pool_path))
    if any(r['split']!='train' or len(r['candidate_ids'])!=4 for r in pool):
        raise ValueError('Only four-candidate train lists are allowed')
    if len(pool)<query_count or steps%2 or query_count%2:
        raise ValueError('Insufficient train pool or invalid budget')
    docs,_=read_split(root,'train')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng=random.Random(seed)
    ordered=sorted(pool,key=lambda r:(-r['initial_kl'],r['query_id']))
    selected=rng.sample(pool,query_count) if mode=='static' else ordered[:query_count//2 if mode=='feedback' else query_count]
    tokenizer=AutoTokenizer.from_pretrained(initial,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(initial,local_files_only=True).to('cuda')
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024.)
    output.mkdir(parents=True)
    trace=[{'round':1,'query_ids':[r['query_id'] for r in selected]}]
    losses=[]
    steps_done,attempts,tokens,selection_tokens=0,0,0,0
    feedback_done=False
    while steps_done<steps:
        if mode=='feedback' and steps_done==steps//2 and not feedback_done:
            model.save_pretrained(output/'round1',safe_serialization=True)
            tokenizer.save_pretrained(output/'round1')
            model.eval()
            used={r['query_id'] for r in selected}
            remaining=[r for r in pool if r['query_id'] not in used]
            priorities=[]
            with torch.inference_mode():
                for start in range(0,len(remaining),4):
                    batch=remaining[start:start+4]
                    scores,n=score_student(model,tokenizer,batch,docs)
                    selection_tokens+=n
                    priorities.extend(zip(disagreement([r['teacher_scores'] for r in batch],scores.cpu().numpy()),batch,strict=True))
            additions=[r for _,r in sorted(priorities,key=lambda p:(-p[0],p[1]['query_id']))[:query_count//2]]
            selected+=additions
            trace.append({'round':2,'new_query_ids':[r['query_id'] for r in additions],
                          'selection':'Highest current student/teacher KL on unused training lists'})
            feedback_done=True
        model.train()
        batch=rng.choices(selected,k=batch_size)
        optimizer.zero_grad(set_to_none=True)
        scores,n=score_student(model,tokenizer,batch,docs,fixed=True)
        target=torch.as_tensor(distribution([r['teacher_scores'] for r in batch]),device='cuda',dtype=torch.float32)
        loss=torch.nn.functional.kl_div(torch.log_softmax(scores/2.,dim=-1),target,reduction='batchmean')*4.
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite distillation loss')
        scale=scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        scaler.step(optimizer)
        scaler.update()
        attempts+=1
        tokens+=n
        losses.append(float(loss.detach()))
        if scaler.get_scale()>=scale:
            steps_done+=1
            if steps_done%40==0:
                print(f'{mode} seed {seed}: {steps_done}/{steps}, KL loss {losses[-1]:.4f}',flush=True)
        if attempts>steps+20:
            raise RuntimeError('Too many AMP overflows')
    model.save_pretrained(output/'final',safe_serialization=True)
    tokenizer.save_pretrained(output/'final')
    signature=hashlib.sha256(pool_path.read_bytes()+f'{mode}:{seed}:{steps}'.encode()).hexdigest()
    report={'created_at':utc_now(),'model_id':'MiniLM-code-distilled','revision':signature,
        'mode':mode,'seed':seed,'optimizer_steps_applied':steps_done,'attempts':attempts,
        'queries_selected':len(selected),'teacher_pool_queries':len(pool),'candidates_per_query':4,
        'learning_rate':2e-5,'temperature':2.,'max_length':512,'query_budget':96,
        'batch_size':batch_size,'input_tokens_consumed':tokens,'padded_token_slots':attempts*batch_size*4*512,
        'feedback_selection_tokens_extra':selection_tokens,'losses':losses,'selection_trace':trace,
        'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
        'device':torch.cuda.get_device_name(),'torch_version':torch.__version__,
        'transformers_version':transformers.__version__,
        'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),
        'scope':'Train-only soft listwise distillation. Same applied update budget; feedback selection inference is additional.'}
    write_json(output/'source.json',report)
    write_json(output/'final/source.json',report)
    print({k:report[k] for k in ['mode','seed','optimizer_steps_applied','queries_selected']},flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','train'])
    parser.add_argument('--root',type=Path,default=Path('data/benchmarks/codesearchnet-python'))
    parser.add_argument('--candidates',type=Path,default=Path('runs/code-distill/candidates'))
    parser.add_argument('--teacher',type=Path,default=Path('data/models/Qwen3-Reranker-0.6B'))
    parser.add_argument('--initial',type=Path,default=Path('data/models/ms-marco-MiniLM-L6-v2'))
    parser.add_argument('--pool',type=Path,default=Path('runs/code-distill/labels/pool.jsonl'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mode',choices=['static','hard','feedback'],default='static')
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    if args.action=='prepare':
        prepare(args.root,args.candidates,args.teacher,args.initial,args.output)
    else:
        train(args.root,args.pool,args.initial,args.output,args.mode,args.seed)


if __name__=='__main__':
    main()
