"""Temperature-matched hard-target control on exactly the static training lists."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from searchdata.code_distillation import train
from searchdata.code_protocol import digest
from searchdata.storage import read_jsonl, write_json, write_jsonl


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,required=True)
    args=parser.parse_args()
    original=Path('runs/code-distill/labels/pool.jsonl')
    pool=Path('runs/code-distill/hard-target/pool.jsonl')
    if not pool.exists():
        # The existing softmax(T=2) then becomes one-hot in float32. These are
        # synthetic control logits, NOT scores returned by the teacher model.
        rows=[{**row,'original_teacher_scores':row['teacher_scores'],
               'teacher_scores':[200.,-200.,-200.,-200.],
               'score_origin':'synthetic one-hot target encoding for matched control'}
              for row in read_jsonl(original)]
        write_jsonl(pool,rows)
        write_json(pool.parent/'source.json',{'original_pool_sha256':digest(original),
            'target':'Released source-function association, one-hot positive; no soft teacher scores used in the loss.',
            'same_filter':'Uses the same teacher-agreement-filtered training pool as static soft distillation.',
            'objective':'4 * cross_entropy(student_logits / 2, positive_index=0)',
            'claim_scope':'Isolates soft vs hard targets, not teacher quality filtering.'})
    output=Path(f'data/models/code-hardtarget-{args.seed}')
    if not output.exists():
        train(Path('data/benchmarks/codesearchnet-python'),pool,
              Path('data/models/ms-marco-MiniLM-L6-v2'),output,'static',args.seed)
    checkpoint=output/'final/model.safetensors'
    result=json.loads((output/'source.json').read_text(encoding='utf-8'))
    signature=hashlib.sha256(pool.read_bytes()+f'static:{args.seed}:480'.encode()).hexdigest()
    if not checkpoint.is_file() or result['revision']!=signature or result['optimizer_steps_applied']!=480:
        raise ValueError('Existing control checkpoint does not match the fixed training configuration')
    result.update({'model_id':'MiniLM-code-hard-target-control','target_type':'one_hot',
                   'teacher_soft_scores_used':False,'teacher_filtered_pool_used':True,
                   'objective':'Temperature-matched hard-label cross-entropy; same static examples and budget.'})
    write_json(output/'source.json',result)
    write_json(output/'final/source.json',result)


if __name__=='__main__':
    main()
