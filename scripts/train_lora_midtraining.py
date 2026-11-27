"""Run auditable LoRA continuation pretraining on a packed causal-token recipe."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

import bitsandbytes as bnb
import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, set_seed

from chunked_causal_loss import causal_loss
from stream_safetensors_model import load_streamed_model


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validation_loss(model, arrays, length, count, domain_count=None):
    model.eval()
    result = {}
    with torch.inference_mode():
        for name, values in arrays.items():
            current_count = domain_count if name == 'domain' and domain_count is not None else count
            available = len(values) // length
            if available < current_count:
                raise ValueError(f'Not enough validation blocks for {name}')
            losses = []
            for index in range(current_count):
                ids = torch.as_tensor(np.array(
                    values[index * length:(index + 1) * length], dtype=np.int64), device='cuda').unsqueeze(0)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    losses.append(float(causal_loss(model, ids)))
            mean = sum(losses) / len(losses)
            result[name] = {'mean_nll': mean, 'perplexity': math.exp(mean),
                            'blocks': current_count, 'predicted_tokens': current_count * (length - 1)}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--tokens', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=1024)
    parser.add_argument('--length', type=int, default=512)
    parser.add_argument('--validation-blocks', type=int, default=64)
    parser.add_argument('--domain-validation-blocks', type=int, help='Override block count for held-out domain documents')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--target-modules', choices=('qv', 'all-linear'), default='qv')
    args = parser.parse_args()
    if args.validation_blocks < 1 or (args.domain_validation_blocks is not None and args.domain_validation_blocks < 1):
        raise ValueError('Validation block counts must be positive')
    if args.output.exists():
        raise FileExistsError('Choose a new output directory')
    manifest = json.loads((args.tokens / 'summary.json').read_text(encoding='utf-8'))
    if manifest['steps'] != args.steps or manifest['sequence_length'] != args.length:
        raise ValueError('Training arguments differ from the packed recipe')
    AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if manifest.get('tokenizer_sha256') and digest(Path(args.model) / 'tokenizer.json') != manifest['tokenizer_sha256']:
        raise ValueError('Model tokenizer differs from the packed recipe tokenizer')
    train = np.load(args.tokens / 'code-train.npy', mmap_mode='r', allow_pickle=False)
    if len(train) != args.steps * args.length:
        raise ValueError('Packed training token count differs from the requested steps')
    validation = {}
    for name in ('code', 'wiki'):
        validation[name] = np.load(args.tokens / f'{name}-validation.npy', mmap_mode='r', allow_pickle=False)
    domain_path = args.tokens / 'domain-validation.npy'
    if domain_path.exists():
        if 'domain_validation' in manifest['datasets'] and digest(domain_path) != manifest['datasets']['domain_validation']['sha256']:
            raise ValueError('Domain validation token hash mismatch')
        validation['domain'] = np.load(domain_path, mmap_mode='r', allow_pickle=False)
    source_file = args.tokens / 'block-sources.jsonl'
    source_rows = [json.loads(line) for line in source_file.read_text(encoding='utf-8').splitlines()]
    if len(source_rows) != args.steps:
        raise ValueError('Training provenance does not cover every step')

    set_seed(args.seed)
    model = load_streamed_model(args.model)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    targets = ['q_proj', 'v_proj'] if args.target_modules == 'qv' else 'all-linear'
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05,
        target_modules=targets, task_type='CAUSAL_LM'))
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = bnb.optim.Adam8bit(trainable, lr=args.learning_rate, weight_decay=0.01)
    warmup = max(1, round(args.steps * 0.05))
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    before = validation_loss(model, validation, args.length, args.validation_blocks, args.domain_validation_blocks)
    args.output.mkdir(parents=True)
    model.train()
    last_loss = None
    with (args.output / 'training-log.jsonl').open('x', encoding='utf-8') as log:
        for step in range(1, args.steps + 1):
            ids = torch.as_tensor(np.array(
                train[(step - 1) * args.length:step * args.length], dtype=np.int64), device='cuda').unsqueeze(0)
            multiplier = min(1.0, step / warmup)
            if step > warmup:
                progress = (step - warmup) / (args.steps - warmup)
                multiplier *= 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2
            for group in optimizer.param_groups:
                group['lr'] = args.learning_rate * multiplier
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = causal_loss(model, ids)
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite loss at step {step}')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True, foreach=False)
            optimizer.step()
            last_loss = float(loss.detach())
            log.write(json.dumps({'step': step, 'source': source_rows[step - 1].get('source'),
                                  'loss': last_loss, 'grad_norm': float(norm),
                                  'learning_rate': optimizer.param_groups[0]['lr']}) + '\n')
            if step == 1 or step % 50 == 0 or step == args.steps:
                log.flush()
                print(f'CPT {step}/{args.steps} loss={last_loss:.4f}', flush=True)
    after = validation_loss(model, validation, args.length, args.validation_blocks, args.domain_validation_blocks)
    model.save_pretrained(args.output / 'adapter')
    summary = {'model': str(args.model), 'recipe': str(args.tokens), 'steps': args.steps,
        'sequence_length': args.length, 'training_input_tokens': len(train),
        'learning_rate': args.learning_rate, 'warmup_steps': warmup, 'seed': args.seed,
        'domain_validation_blocks': args.domain_validation_blocks,
        'rank': args.rank, 'target_modules': targets,
        'optimizer': 'bitsandbytes Adam8bit, LoRA BF16 forward autocast',
        'loss': 'Exact shifted causal cross-entropy, 64-token checkpointed chunks',
        'trainable_parameters': sum(parameter.numel() for parameter in trainable),
        'source_blocks': dict(Counter(row.get('source') for row in source_rows)),
        'token_manifest_sha256': digest(args.tokens / 'summary.json'),
        'training_plan_sha256': digest(source_file), 'initial_validation': before,
        'final_validation': after, 'last_loss': last_loss,
        'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
        'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(),
        'elapsed_seconds': time.monotonic() - started,
        'scope': 'Fixed-model LoRA continuation pretraining. Downstream code execution is the primary metric.'}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
