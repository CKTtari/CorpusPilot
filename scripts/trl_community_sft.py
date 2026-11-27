"""Bounded TRL SFT experiment on complete historical question-answer pairs."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import transformers
import trl
from community_sft import examples
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--questions', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=80)
    ap.add_argument('--max-length', type=int, default=512)
    ap.add_argument('--min-answer-tokens', type=int, default=16)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--all-source-training', action='store_true',
                    help='Use all source training examples; external validation remains separate')
    ap.add_argument('--preserve-source-order', action='store_true',
                    help='Preserve manifest order before the seeded trainer sampler')
    ap.add_argument('--stream-model', action='store_true',
                    help='Stream and verify local BF16 tied model tensors onto GPU')
    ap.add_argument('--initial-adapter', type=Path, help='Start from an existing trainable LoRA adapter')
    ap.add_argument('--format-mode', choices=('chat', 'completion'), default='chat')
    ap.add_argument('--lr-scheduler', choices=('constant', 'cosine'), default='constant')
    ap.add_argument('--warmup-ratio', type=float, default=0.0)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new output directory')
    args.output.mkdir(parents=True)
    # SFTTrainer creates PEFT adapters before Trainer.__init__ applies its seed.
    # Seed explicitly before model/adapter construction to make initialization controlled.
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if args.min_answer_tokens < 1:
        raise ValueError('Minimum answer length must be positive')
    if not 0.0 <= args.warmup_ratio < 1.0:
        raise ValueError('Warmup ratio must be in [0, 1)')
    groups = examples(args.questions, tokenizer, args.max_length, 6000, 6000, True, args.min_answer_tokens,
                      args.format_mode)
    if args.all_source_training:
        groups['train'] += groups['dev']
    if args.preserve_source_order:
        ordered_ids = [json.loads(line)['query_id'] for line in
                       args.questions.read_text(encoding='utf-8').splitlines() if line]
        if len(ordered_ids) != len(set(ordered_ids)):
            raise ValueError('Source order requires unique IDs')
        positions = {qid: index for index, qid in enumerate(ordered_ids)}
        groups['train'].sort(key=lambda row: positions[row[0]])
    records = [{'input_ids': tokens, 'completion_mask': [int(label != -100) for label in labels]}
               for _, tokens, labels in groups['train']]
    if not records:
        raise ValueError('No eligible complete training examples')
    if args.stream_model:
        from stream_safetensors_model import load_streamed_model

        model = load_streamed_model(args.model)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                     device_map={'': 0}, local_files_only=True)
    peft_config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                             target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM')
    if args.initial_adapter:
        model = PeftModel.from_pretrained(model, args.initial_adapter, is_trainable=True)
        peft_config = None
    model.config.use_cache = False
    config = SFTConfig(output_dir=str(args.output), max_steps=args.steps, max_length=args.max_length,
        per_device_train_batch_size=1, gradient_accumulation_steps=1, learning_rate=1e-4,
        lr_scheduler_type=args.lr_scheduler, warmup_ratio=args.warmup_ratio, weight_decay=0, seed=args.seed,
        bf16=True, gradient_checkpointing=True, completion_only_loss=True, packing=False,
        save_strategy='no', logging_steps=10, report_to='none', dataloader_num_workers=0)
    trainer = SFTTrainer(model=model, args=config, train_dataset=Dataset.from_list(records),
        processing_class=tokenizer,
        peft_config=peft_config)
    first = trainer.data_collator([trainer.train_dataset[0]])
    labels = first['labels'][0]
    if not (labels == -100).any() or not (labels != -100).any():
        raise ValueError('Expected both masked prompt and unmasked answer tokens')
    initial_digest = hashlib.sha256()
    for name, parameter in sorted(trainer.model.named_parameters()):
        if parameter.requires_grad:
            initial_digest.update(name.encode('utf-8'))
            initial_digest.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    output = trainer.train()
    trainer.model.save_pretrained(args.output / 'adapter')
    result = {'model': str(args.model), 'trl': trl.__version__, 'transformers': transformers.__version__,
              'dataset_sha256': hashlib.sha256(args.questions.read_bytes()).hexdigest(),
              'source_examples': sum(1 for line in args.questions.read_text(encoding='utf-8').splitlines() if line),
              'train_examples': len(records), 'held_out_internal_examples': 0 if args.all_source_training else len(groups['dev']),
              'maximum_encoded_tokens': max(len(record['input_ids']) for record in records),
              'tokens_in_training_examples': sum(len(record['input_ids']) for record in records),
              'answer_tokens_in_training_examples': sum(sum(record['completion_mask']) for record in records),
              'minimum_answer_tokens': args.min_answer_tokens,
              'initial_adapter': str(args.initial_adapter) if args.initial_adapter else None,
              'seed': args.seed, 'initial_trainable_sha256': initial_digest.hexdigest(),
              'lr_scheduler_type': args.lr_scheduler, 'warmup_ratio': args.warmup_ratio,
              'steps': output.global_step, 'max_length': args.max_length,
              'train_loss': output.training_loss, 'completion_only_loss': True,
              'preserve_source_order': args.preserve_source_order,
              'stream_model': args.stream_model,
              'format_mode': args.format_mode,
              'first_example_masked_tokens': int((labels == -100).sum()),
              'first_example_answer_tokens': int((labels != -100).sum()),
              'gpu': torch.cuda.get_device_name(0), 'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
              'elapsed_seconds': time.monotonic()-started,
              'scope': 'Single-seed feasibility; complete-pair filtering changes sample distribution. '
                       'Compare downstream quality and retention, not train loss alone.'}
    (args.output / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
