"""Audit measured training budgets and controls without publishing raw code or keys."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from searchdata.code_protocol import digest
from searchdata.storage import utc_now, write_json


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def call_usage(root):
    calls=[load(p) for p in Path(root).glob('call-*.json')]
    usage=Counter()
    for record in calls:
        usage.update({k:v for k,v in (record.get('usage') or {}).items() if isinstance(v,(int,float))})
    return {'attempts':len(calls),'statuses':dict(Counter(r['status'] for r in calls)),
            'reported_usage_received_only':dict(usage)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--protocol',type=Path,default=Path('configs/code-learning-protocol.json'))
    args=parser.parse_args()
    protocol_path=args.protocol
    original_protocol=Path('configs/code-learning-protocol.json')
    supplement=load('configs/code-learning-supplement.json')
    selection=load('configs/code-learning-selection.json')
    if (supplement['parent_protocol_sha256']!=digest(original_protocol) or
            supplement['control_source_sha256']!=digest(Path('src/searchdata/code_hard_target.py')) or
            selection['code_sha256']!=digest(Path('src/searchdata/code_selection.py'))):
        raise ValueError('Frozen comparison or selection source changed')
    costs={}
    traces={}
    fields=['optimizer_steps_applied','attempts','queries_selected','teacher_pool_queries',
            'candidates_per_query','batch_size','input_tokens_consumed','padded_token_slots',
            'feedback_selection_tokens_extra','trainable_parameters','peak_cuda_allocated_bytes',
            'torch_version','transformers_version','device','learning_rate','temperature','max_length','query_budget']
    for mode in ['static','hard','feedback','hardtarget']:
        for seed in [42,43,44]:
            prefix='code-hardtarget' if mode=='hardtarget' else f'code-distill-{mode}'
            metadata=load(f'data/models/{prefix}-{seed}/source.json')
            if metadata['optimizer_steps_applied']!=480 or metadata['queries_selected']!=1024:
                raise ValueError('Training budget does not match the frozen protocol')
            costs[f'{mode}_{seed}']={key:metadata[key] for key in fields}
            traces[f'{mode}_{seed}']=metadata['selection_trace']
    controls={}
    for seed in [42,43,44]:
        static=traces[f'static_{seed}'][0]['query_ids']
        hardtarget=traces[f'hardtarget_{seed}'][0]['query_ids']
        if static!=hardtarget:
            raise ValueError('Hard-target and soft-target controls used different training examples')
        hard=set(traces[f'hard_{seed}'][0]['query_ids'])
        feedback=traces[f'feedback_{seed}'][1]['new_query_ids']
        controls[str(seed)]={'static_vs_hardtarget_same_ordered_queries':True,
            'feedback_new_queries':len(feedback),
            'feedback_new_outside_initial_one_shot_top1024':sum(q not in hard for q in feedback)}
    early=call_usage('runs/training/langchain-teacher-pilot/teacher_calls')
    binary=call_usage('runs/code-learning/labels/teacher_calls')
    choice=load('runs/code-distill/model-choice.json')
    report={'created_at':utc_now(),'dataset':load('data/benchmarks/codesearchnet-python/prepared.json'),
        'teacher_labels':load('runs/code-distill/labels/summary.json'),
        'training_costs':costs,'selection_control_checks':controls,
        'soft_vs_hard_target_scope':'Same filtered training data and batch RNG; targets differ. Does not isolate teacher filtering.',
        'paid_api_history':{'early_document_pilot':early,'code_binary_pilot':binary,
            'observed_attempts_total':early['attempts']+binary['attempts'],
            'reported_total_tokens_received_only':sum(x['reported_usage_received_only'].get('total_tokens',0) for x in [early,binary]),
            'received_payloads_are_not_necessarily_valid_json':True,
            'binary_pilot_used_in_final_soft_or_hard_target_pool':False},
        'final_training_paid_calls':0,'model_choice':choice,
        'frozen_protocol_sha256':digest(protocol_path),
        'limits':['Single-machine offline workload, not online A/B or production cluster throughput.',
                  'Source-function associations, not comprehensive human relevance judgments.',
                  'Feedback advantage requires matched-budget controls, not merely R2 > R1.']}
    write_json(Path('reports/code-training-audit-2026-10-28.json'),report)
    write_json(Path('reports/code-model-choice-2026-10-28.json'),choice)
    print('All 12 training budgets and same-data controls verified; audit exported',flush=True)


if __name__=='__main__':
    main()
