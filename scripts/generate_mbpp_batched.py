"""Greedy batched MBPP generation, with task-level EOS and truncation accounting."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--batch-size', type=int, default=4, choices=range(1, 9))
    parser.add_argument('--max-new-tokens', type=int, default=768)
    parser.add_argument('--limit', type=int, default=0, help='Debug only; 0 runs the full dataset')
    parser.add_argument('--stream-model', action='store_true')
    parser.add_argument('--format-mode', choices=('chat', 'completion'), default='chat')
    parser.add_argument('--chat-stop', action='store_true', help='Also stop at the Qwen chat end-of-turn token')
    parser.add_argument('--contexts', type=Path, help='Precomputed prompt-only documentation matches')
    parser.add_argument('--context-tokens', type=int, default=384)
    parser.add_argument('--context-renderer', choices=('markdown', 'api-evidence'), default='markdown')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a new output directory')
    rows = sorted(pq.read_table(args.dataset).to_pylist(), key=lambda r: r['task_id'])
    if args.limit:
        rows = rows[:args.limit]
    by_task = {}
    if args.contexts:
        from api_doc_evidence import add_document_context
        for line in args.contexts.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            if row['task_id'] in by_task:
                raise ValueError('Duplicate context task ID')
            by_task[row['task_id']] = row['contexts']
        if not {row['task_id'] for row in rows} <= by_task.keys():
            raise ValueError('Contexts do not cover every generation task')
    elif args.context_renderer != 'markdown':
        raise ValueError('A context renderer requires documentation matches')
    args.output.mkdir(parents=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side='left')
    if args.stream_model:
        from stream_safetensors_model import load_streamed_model

        model = load_streamed_model(args.model)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
            device_map={'': 0}, local_files_only=True)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    if args.chat_stop:
        chat_stop = tokenizer.convert_tokens_to_ids('<|im_end|>')
        if chat_stop is None or chat_stop == tokenizer.unk_token_id:
            raise ValueError('Tokenizer has no Qwen chat end-of-turn token')
        eos_ids.add(chat_stop)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with (args.output / 'samples.jsonl').open('x', encoding='utf-8') as out:
        for offset in range(0, len(rows), args.batch_size):
            batch = rows[offset:offset + args.batch_size]
            prompts = []
            context_metadata = []
            for row in batch:
                if not row['test_list']:
                    raise ValueError('Missing public example')
                prompt = ('Write Python code solving the following task. Return only Python code.\n'
                          + row['text'] + '\nExample expected behavior:\n' + row['test_list'][0])
                contexts = [dict(item) for item in by_task.get(row['task_id'], [])]
                if args.contexts:
                    prompt, count = add_document_context(prompt, row['text'], contexts, tokenizer,
                                                         args.context_tokens, args.context_renderer)
                    context_metadata.append({'context_tokens': count, 'context_sources': [
                        {key: value for key, value in item.items() if key != 'text'} for item in contexts]})
                else:
                    context_metadata.append({})
                prompts.append(prompt)
            formatted = ([tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                tokenize=False, add_generation_prompt=True) for prompt in prompts]
                if args.format_mode == 'chat' else [prompt + '\n' for prompt in prompts])
            encoded = tokenizer(formatted, add_special_tokens=False, padding=True, return_tensors='pt').to('cuda')
            with torch.no_grad():
                result = model.generate(**encoded, max_new_tokens=args.max_new_tokens,
                    do_sample=False, pad_token_id=tokenizer.pad_token_id, eos_token_id=sorted(eos_ids))
            for row, prompt, meta, ids in zip(batch, prompts, context_metadata,
                                             result[:, encoded['input_ids'].shape[1]:], strict=True):
                tokens = ids.tolist()
                stop = next((i for i, token in enumerate(tokens) if token in eos_ids), None)
                used = tokens[:stop + 1] if stop is not None else tokens
                record = {'task_id': row['task_id'], 'prompt': prompt,
                          'completion': tokenizer.decode(used, skip_special_tokens=True), **meta,
                          'generated_tokens': len(used), 'reached_token_limit': stop is None and len(used) >= args.max_new_tokens}
                out.write(json.dumps(record, ensure_ascii=False) + '\n')
            out.flush()
            print(f'generated {min(offset + len(batch), len(rows))}/{len(rows)}', flush=True)
    report = {'model': str(args.model), 'adapter': str(args.adapter) if args.adapter else None,
              'dataset': str(args.dataset), 'dataset_sha256': hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
              'questions': len(rows), 'max_new_tokens': args.max_new_tokens, 'batch_size': args.batch_size,
              'decoding': 'greedy', 'format_mode': args.format_mode, 'stop_token_ids': sorted(eos_ids), 'debug_subset': bool(args.limit),
              'contexts_sha256': hashlib.sha256(args.contexts.read_bytes()).hexdigest() if args.contexts else None,
              'context_renderer': args.context_renderer, 'context_tokens_limit': args.context_tokens if args.contexts else 0,
              'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
              'elapsed_seconds': time.monotonic() - start,
              'scope': 'Generation only; compare batching against single-item outputs before interpreting changes.'}
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
