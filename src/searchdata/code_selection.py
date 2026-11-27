"""Choose the method using development means before scoring any final test run."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from searchdata.storage import utc_now, write_json


def main():
    groups={}
    for mode in ['static','hard','feedback','hardtarget']:
        scores=[json.loads(Path(f'runs/code-distill/{mode}-{seed}/validation/summary.json').read_text())['metrics']
                for seed in [42,43,44]]
        groups[mode]={key:float(np.mean([s[key] for s in scores])) for key in ['mrr@10','recall@1']}
    chosen=sorted(groups,key=lambda name:(-groups[name]['mrr@10'],-groups[name]['recall@1'],name))[0]
    prefix='code-hardtarget' if chosen=='hardtarget' else f'code-distill-{chosen}'
    report={'chosen_at':utc_now(),'selection_data':'Validation only; before test candidate metrics or model scoring.',
            'selection_rule':'Highest mean validation MRR@10 over seeds42/43/44; tie by recall1, then name.',
            'primary_protocol_unchanged':'Static soft vs pretrained remains the prespecified primary comparison; all methods reported.',
            'validation_means':groups,'method_of_record':chosen,'deployment_seed':42,
            'checkpoint':f'data/models/{prefix}-42/final','seed_rule':'42 fixed in advance, never best test seed.'}
    path=Path('runs/code-distill/model-choice.json')
    if path.exists():
        raise ValueError('Model selection already recorded; do not redo it after test results')
    write_json(path,report)
    print(f'Pre-test method of record: {chosen}; fixed seed42',flush=True)


if __name__=='__main__':
    main()
