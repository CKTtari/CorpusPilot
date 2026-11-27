"""Tokenize versioned code and general-text corpora without truncating documents."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--corpus', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.eos_token_id is None or len(tokenizer) >= 2**32:
        raise ValueError('Tokenizer needs an EOS token and uint32 vocabulary')
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {}
    for domain in ('code', 'wiki'):
        for split in ('train', 'validation'):
            path = args.corpus / f'{domain}-{split}.jsonl'
            rows = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s]
            rng = random.Random(f'{args.seed}:{domain}:{split}')
            rng.shuffle(rows)
            tokens, spans = [], []
            for offset in range(0, len(rows), 64):
                batch = rows[offset:offset + 64]
                encoded = tokenizer([r['text'] for r in batch], add_special_tokens=False,
                                    truncation=False, return_attention_mask=False)['input_ids']
                for row, ids in zip(batch, encoded, strict=True):
                    start = len(tokens)
                    tokens.extend(ids)
                    tokens.append(tokenizer.eos_token_id)
                    spans.append({'doc_id': row.get('doc_id'), 'repository': row.get('repository'),
                                  'source_url': row.get('source_url'), 'start': start, 'end': len(tokens)})
            target = args.output / f'{domain}-{split}.npy'
            with target.open('xb') as f:
                np.save(f, np.asarray(tokens, dtype=np.uint32), allow_pickle=False)
            span_path = args.output / f'{domain}-{split}-spans.jsonl'
            with span_path.open('x', encoding='utf-8') as f:
                for row in spans:
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')
            summary[f'{domain}_{split}'] = {'documents': len(rows), 'tokens_including_eos': len(tokens),
                'sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
                'input_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
            print(domain, split, len(rows), len(tokens), flush=True)
    report = {'source': str(args.corpus), 'tokenizer': str(args.model), 'seed': args.seed,
              'eos_token_id': tokenizer.eos_token_id, 'datasets': summary,
              'scope': 'All document tokens retained; EOS delimits adjacent documents. '
                       'Ordinary causal attention may cross document boundaries within a packed block.'}
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
