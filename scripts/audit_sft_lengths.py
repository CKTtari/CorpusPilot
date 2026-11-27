"""Record token length and reasons for excluding complete SFT pairs."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--questions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--min-answer-tokens', type=int, default=16)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a new output file')
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    rows = [json.loads(x) for x in args.questions.read_text(encoding='utf-8').splitlines() if x]
    decisions, lengths = [], []
    source_totals = {}
    for row in rows:
        title = row['title']
        user = {'role': 'user', 'content': (title + '\n' if title else '') + row['question_text']}
        answer = {'role': 'assistant', 'content': row['answer_text']}
        prefix = tokenizer.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
        text = tokenizer.apply_chat_template([user, answer], tokenize=False, add_generation_prompt=False)
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        length = len(encoded['input_ids'])
        answer_tokens = sum(start >= len(prefix) and end > start for start, end in encoded['offset_mapping'])
        if len(row['question_text']) > 6000 or len(row['answer_text']) > 6000:
            reason = 'character_limit'
        elif length > args.max_length:
            reason = 'token_limit'
        elif answer_tokens < args.min_answer_tokens:
            reason = 'short_answer'
        else:
            reason = 'eligible'
        lengths.append(length)
        source = str(row.get('selection_group') or 'unspecified')
        group = source_totals.setdefault(source, {'examples': 0, 'input_tokens': 0,
                                                   'answer_tokens': 0, 'eligible_examples': 0,
                                                   'eligible_input_tokens': 0, 'eligible_answer_tokens': 0})
        group['examples'] += 1
        group['input_tokens'] += length
        group['answer_tokens'] += answer_tokens
        if reason == 'eligible':
            group['eligible_examples'] += 1
            group['eligible_input_tokens'] += length
            group['eligible_answer_tokens'] += answer_tokens
        decisions.append({'query_id': row['query_id'], 'tokens': length,
                          'answer_tokens': answer_tokens, 'decision': reason, 'selection_group': source})
    report = {'dataset_sha256': hashlib.sha256(args.questions.read_bytes()).hexdigest(),
              'model': str(args.model), 'total': len(rows), 'max_length': args.max_length,
              'minimum_answer_tokens': args.min_answer_tokens,
              'max_observed_tokens': max(lengths), 'counts': dict(Counter(x['decision'] for x in decisions)),
              'source_totals': source_totals,
              'source_totals_scope': 'Manifest tokens before sampling; answer tokens approximate unmasked supervision, not optimizer weighting.',
              'decisions': decisions}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != 'decisions'}, indent=2))


if __name__ == '__main__':
    main()
