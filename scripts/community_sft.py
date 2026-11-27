"""A bounded LoRA feasibility experiment on historical community QA.

Validation is a development split, not the independently collected future test set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def examples(path, tokenizer, max_length, question_chars=1000, answer_chars=1800,
             reject_truncated=False, min_answer_tokens=16, format_mode='chat'):
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]
    partitions = {'train': [], 'dev': []}
    for row in rows:
        if reject_truncated and (len(row['question_text']) > question_chars or
                                 len(row['answer_text']) > answer_chars):
            continue
        title = row['title']
        user = {'role': 'user', 'content': (title + '\n' if title else '') + row['question_text'][:question_chars]}
        answer = {'role': 'assistant', 'content': row['answer_text'][:answer_chars]}
        if format_mode == 'chat':
            prefix = tokenizer.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
            text = tokenizer.apply_chat_template([user, answer], tokenize=False, add_generation_prompt=False)
        elif format_mode == 'completion':
            prefix = user['content'] + '\n'
            text = prefix + answer['content'] + (tokenizer.eos_token or '')
        else:
            raise ValueError('Unknown SFT format')
        if not text.startswith(prefix):
            raise ValueError('Chat template text prefix mismatch')
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if reject_truncated and len(encoded['input_ids']) > max_length:
            continue
        encoded['input_ids'] = encoded['input_ids'][:max_length]
        encoded['offset_mapping'] = encoded['offset_mapping'][:max_length]
        whole = encoded['input_ids']
        # A token that straddles the prompt boundary is masked as well.
        labels = [token if start >= len(prefix) and end > start else -100
                  for token, (start, end) in zip(whole, encoded['offset_mapping'], strict=True)]
        if sum(x != -100 for x in labels) < min_answer_tokens:
            continue
        group = 'dev' if int(hashlib.sha256(row['query_id'].encode()).hexdigest()[:8], 16) % 10 == 0 else 'train'
        partitions[group].append((row['query_id'], whole, labels))
    return partitions


def dev_loss(model, dataset):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for _, tokens, labels in dataset:
            x = torch.tensor([tokens], device='cuda')
            y = torch.tensor([labels], device='cuda')
            count = sum(v != -100 for v in labels)
            loss = model(input_ids=x, labels=y, use_cache=False).loss
            total_loss += float(loss) * count
            total_tokens += count
    return {'answer_token_nll': total_loss / total_tokens, 'answer_tokens': total_tokens,
            'examples': len(dataset)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--questions', type=Path, required=True)
    ap.add_argument('--replay', type=Path, help='Optional general instruction JSONL')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=80)
    ap.add_argument('--max-length', type=int, default=512)
    ap.add_argument('--question-chars', type=int, default=1000)
    ap.add_argument('--answer-chars', type=int, default=1800)
    ap.add_argument('--reject-truncated', action='store_true')
    ap.add_argument('--fixed-dev-512', action='store_true',
                    help='Use original 512-token dev construction for a paired diagnostic')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new output directory; keep previous runs')
    args.output.mkdir(parents=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    started = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    partitions = examples(args.questions, tokenizer, args.max_length, args.question_chars,
                          args.answer_chars, args.reject_truncated)
    if args.fixed_dev_512:
        partitions['dev'] = examples(args.questions, tokenizer, 512)['dev']
    replay = (examples(args.replay, tokenizer, args.max_length, args.question_chars,
                       args.answer_chars, args.reject_truncated)['train'] if args.replay else [])
    if args.replay and not replay:
        raise ValueError('No usable replay examples')
    if not partitions['train'] or not partitions['dev']:
        raise ValueError('Both training and development examples are required')
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 local_files_only=True).to('cuda')
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
    torch.cuda.reset_peak_memory_stats()
    before = dev_loss(model, partitions['dev'])
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    rng = random.Random(args.seed)
    order = list(partitions['train'])
    replay_order = list(replay)
    rng.shuffle(order)
    rng.shuffle(replay_order)
    domain_count = replay_count = training_tokens = 0
    model.train()
    for step in range(args.steps):
        if replay_order and (step + 1) % 4 == 0:
            _, tokens, labels = replay_order[replay_count % len(replay_order)]
            replay_count += 1
        else:
            _, tokens, labels = order[domain_count % len(order)]
            domain_count += 1
        training_tokens += len(tokens)
        x = torch.tensor([tokens], device='cuda')
        y = torch.tensor([labels], device='cuda')
        loss = model(input_ids=x, labels=y, use_cache=False).loss
        if not torch.isfinite(loss):
            raise ValueError('Non-finite loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if (step+1) % 10 == 0:
            print(f'step {step+1}/{args.steps}, train loss {float(loss.detach()):.4f}', flush=True)
    after = dev_loss(model, partitions['dev'])
    model.save_pretrained(args.output / 'adapter')
    result = {'model': str(args.model), 'gpu': torch.cuda.get_device_name(0), 'seed': args.seed,
              'steps': args.steps, 'max_length': args.max_length, 'train_examples': len(partitions['train']),
              'question_character_limit': args.question_chars, 'answer_character_limit': args.answer_chars,
              'reject_truncated': args.reject_truncated,
              'fixed_dev_512': args.fixed_dev_512,
              'domain_updates': domain_count, 'replay_updates': replay_count,
              'training_input_tokens': training_tokens,
              'replay_examples': len(replay),
              'dev_examples': len(partitions['dev']), 'dev_before': before, 'dev_after': after,
              'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
              'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
              'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(),
              'elapsed_seconds': time.monotonic()-started,
              'questions_sha256': hashlib.sha256(args.questions.read_bytes()).hexdigest(),
              'replay_sha256': hashlib.sha256(args.replay.read_bytes()).hexdigest() if args.replay else None,
              'split': 'SHA256(query_id) mod 10; dev is used for iteration, not final test',
              'limitations': 'Community accepted answers are weak labels; NLL is not answer correctness.'}
    (args.output / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
