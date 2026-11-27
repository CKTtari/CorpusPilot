"""Matched-budget static, hard-example and two-round feedback training."""
from __future__ import annotations

import argparse
import gc
import hashlib
import random
from pathlib import Path

import numpy as np

from searchdata.code_learning import paired_inputs
from searchdata.storage import read_jsonl, utc_now, write_json, write_jsonl


def score_batch(model, tokenizer, batch, side, device, fixed_padding=False):
    encoded=paired_inputs(tokenizer,[p['query'] for p in batch],[p[side]['text'] for p in batch],
                          device,fixed_padding=fixed_padding)
    return model(**encoded).logits.float().flatten(),int(encoded['attention_mask'].sum())


def choose_pairs(pool: list[dict], mode: str, count: int, seed: int) -> list[dict]:
    if count>len(pool):
        raise ValueError(f'Need {count} verified pairs, only {len(pool)} available')
    if mode=='static':
        return random.Random(seed).sample(pool,count)
    if mode=='hard':
        return sorted(pool,key=lambda p:(p['initial_margin'],p['pair_id']))[:count]
    raise ValueError('Unknown selection mode')


def train_code_reranker(pool_path: Path, initial_model: Path, output: Path,
                        mode: str = 'static', seed: int = 42, steps: int = 240,
                        pair_count: int = 256, batch_size: int = 8):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if mode not in {'static','hard','feedback'} or steps<2 or pair_count%2:
        raise ValueError('Invalid training mode or budget')
    if output.exists():
        raise ValueError('Use a new output directory; previous runs are retained')
    pool=list(read_jsonl(pool_path))
    if any(p['split']!='train' for p in pool):
        raise ValueError('Only training pairs can be used')
    for p in pool:
        if p.get('label_source') not in {'released_positive_api_weak_negative','released_positive_api_qwen_agreement_negative'} or not p.get('negative_reason'):
            raise ValueError('Unverified negative detected')
    if len({p['pair_id'] for p in pool})!=len(pool):
        raise ValueError('Duplicate pair IDs')
    if len(pool)<pair_count:
        raise ValueError('Insufficient verified training pairs')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device='cuda'
    tokenizer=AutoTokenizer.from_pretrained(initial_model,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(initial_model,local_files_only=True).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024.)
    rng=random.Random(seed)
    selected=choose_pairs(pool,'hard' if mode=='feedback' else mode,
                          pair_count//2 if mode=='feedback' else pair_count,seed)
    output.mkdir(parents=True)
    selected_trace=[{'round':1,'pair_ids':[p['pair_id'] for p in selected]}]
    losses,consumed_tokens=[],0
    applied_steps,attempts,feedback_done=0,0,False
    while applied_steps<steps:
        attempts+=1
        if attempts>steps+20:
            raise RuntimeError('Too many mixed-precision overflows')
        if mode=='feedback' and applied_steps==steps//2 and not feedback_done:
            model.save_pretrained(output/'round1',safe_serialization=True)
            tokenizer.save_pretrained(output/'round1')
            model.eval()
            remaining=[p for p in pool if p['pair_id'] not in {x['pair_id'] for x in selected}]
            rescored=[]
            with torch.inference_mode():
                for start in range(0,len(remaining),16):
                    batch=remaining[start:start+16]
                    with torch.autocast('cuda',dtype=torch.float16):
                        pos,_=score_batch(model,tokenizer,batch,'positive',device)
                        neg,_=score_batch(model,tokenizer,batch,'negative',device)
                    margins=(pos-neg).cpu().tolist()
                    rescored.extend(zip(margins,batch,strict=True))
            additions=[p for _,p in sorted(rescored,key=lambda x:(x[0],x[1]['pair_id']))[:pair_count//2]]
            selected+=additions
            selected_trace.append({'round':2,'new_pair_ids':[p['pair_id'] for p in additions],
                                   'rule':'R1 rescores unused verified train pairs; lowest current margin selected'})
            model.train()
            feedback_done=True
        model.train()
        batch=rng.choices(selected,k=batch_size)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            positive,pos_tokens=score_batch(model,tokenizer,batch,'positive',device,fixed_padding=True)
            negative,neg_tokens=score_batch(model,tokenizer,batch,'negative',device,fixed_padding=True)
            consumed_tokens+=pos_tokens+neg_tokens
            loss=torch.nn.functional.softplus(-(positive-negative)).mean()
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite training loss')
        scale_before=scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach()))
        if scaler.get_scale()>=scale_before:
            applied_steps+=1
            if applied_steps%40==0:
                print(f'{mode} seed {seed} {applied_steps}/{steps}, loss={losses[-1]:.4f}',flush=True)
    model.save_pretrained(output/'final',safe_serialization=True)
    tokenizer.save_pretrained(output/'final')
    signature=hashlib.sha256((pool_path.read_text(encoding='utf-8')+mode+str(seed)+str(steps)).encode()).hexdigest()
    report={'created_at':utc_now(),'model_id':'MiniLM-code-reranker','revision':signature,
            'mode':mode,'seed':seed,'steps':steps,'batch_size':batch_size,'pair_count':len(selected),
            'input_tokens_consumed':consumed_tokens,'losses':losses,'learning_rate':2e-5,
            'optimizer_steps_applied':applied_steps,'forward_backward_attempts':attempts,
            'padded_token_slots':attempts*batch_size*2*512,
            'max_length':512,'query_budget':96,'selection_trace':selected_trace,
            'distinct_queries':len({p['query_id'] for p in selected}),
            'annotated_pool_available':len(pool),'initial_misordered_selected':sum(p['initial_margin']<0 for p in selected),
            'scope':'Fixed-step matched training budget; actual tokens reported, not assumed identical. Hold-out data not loaded.'}
    write_json(output/'source.json',report)
    write_json(output/'final/source.json',report)
    write_jsonl(output/'selected_pairs.jsonl',({'pair_id':p['pair_id'],'query_id':p['query_id']} for p in selected))
    del model,optimizer
    gc.collect()
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--pool',type=Path,default=Path('runs/code-learning/labels/quality_pairs.jsonl'))
    parser.add_argument('--initial',type=Path,default=Path('data/models/ms-marco-MiniLM-L6-v2'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mode',choices=['static','hard','feedback'],default='static')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--steps',type=int,default=240)
    parser.add_argument('--pair-count',type=int,default=256)
    args=parser.parse_args()
    result=train_code_reranker(args.pool,args.initial,args.output,args.mode,args.seed,args.steps,args.pair_count)
    print({k:result[k] for k in ['mode','seed','steps','pair_count','input_tokens_consumed']},flush=True)


if __name__=='__main__':
    main()
