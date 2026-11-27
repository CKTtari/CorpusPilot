"""Expand training failure queries into concrete standard-library documentation searches."""
import argparse
import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from searchdata.retrieval import BM25Index
from searchdata.teacher import load_teacher_env


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--old-plan', type=Path, required=True)
    p.add_argument('--chunks', type=Path, action='append', required=True)
    p.add_argument('--env', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    plans = read(args.old_plan)
    docs = [r for path in args.chunks for r in read(path)]
    by_id = {r['doc_id']: r for r in docs}
    if len(by_id) != len(docs) or len({r['task_id'] for r in plans}) != len(plans):
        raise ValueError('Duplicate IDs')
    index = BM25Index(docs, tokenizer_mode='code')
    load_teacher_env(args.env)
    base, model, key = (os.environ.get(k, '') for k in ('TEACHER_API_BASE', 'TEACHER_MODEL', 'TEACHER_API_KEY'))
    base = base.rstrip('/')
    if urlsplit(base).scheme != 'https' or not urlsplit(base).hostname or not model or not key:
        raise ValueError('Set TEACHER_API_BASE (HTTPS), TEACHER_MODEL and TEACHER_API_KEY')
    args.output.mkdir(parents=True, exist_ok=False)
    with httpx.Client(timeout=120, follow_redirects=False, headers={'Authorization': 'Bearer ' + key}) as client:
        with (args.output / 'plan.jsonl').open('x', encoding='utf-8') as output, \
             (args.output / 'planner-trace.jsonl').open('x', encoding='utf-8') as trace:
            for row in plans:
                prompt = {'problem': row['question_text'],
                          'task': 'Suggest up to three concrete Python standard-library API names useful '
                          'for solving this problem (for example collections.Counter or str.split). '
                          'Return JSON {"apis": ["name", ...]}. Return an empty list if none would help. '
                          'Do not solve the problem or invent an API.'}
                response = client.post(base + '/chat/completions', json={'model': model,
                    'messages': [{'role': 'system', 'content': 'Plan Python documentation search. JSON only.'},
                                 {'role': 'user', 'content': json.dumps(prompt, ensure_ascii=False)}],
                    'temperature': 0, 'max_tokens': 300,
                    'response_format': {'type': 'json_object'}})
                response.raise_for_status()
                payload = response.json()
                content = payload['choices'][0]['message'].get('content') or ''
                try:
                    value = json.loads(content)
                    apis = value['apis']
                    if not isinstance(apis, list) or len(apis) > 3 or any(
                        not isinstance(api, str) or not re.fullmatch(r'[A-Za-z_][\w.]{0,79}', api) for api in apis):
                        raise ValueError('Invalid API list')
                    status = 'valid'
                except (KeyError, TypeError, ValueError):
                    apis, status = [], 'invalid'
                refs, selected = [], set()
                for api in apis:
                    exact = api.casefold()
                    hits = index.search(api, limit=30)
                    matching = [h for h in hits if h['score'] > 0 and exact in by_id[h['doc_id']]['text'].casefold()]
                    for h in matching:
                        if h['doc_id'] not in selected:
                            doc = by_id[h['doc_id']]
                            refs.append({'doc_id': h['doc_id'], 'source_url': doc['source_url'],
                                         'score': h['score'], 'text': doc['text'], 'planner_api': api})
                            selected.add(h['doc_id'])
                            break
                for h in index.search(row['search_query'], limit=3):
                    if len(refs) >= 3:
                        break
                    if h['score'] > 0 and h['doc_id'] not in selected:
                        doc = by_id[h['doc_id']]
                        refs.append({'doc_id': h['doc_id'], 'source_url': doc['source_url'],
                                     'score': h['score'], 'text': doc['text']})
                        selected.add(h['doc_id'])
                if not refs:
                    raise ValueError('No retrieved references')
                output.write(json.dumps({**row, 'contexts': refs}, ensure_ascii=False) + '\n')
                output.flush()
                trace.write(json.dumps({'task_id': row['task_id'], 'status': status, 'apis': apis,
                    'matched_apis': [r['planner_api'] for r in refs if 'planner_api' in r],
                    'content': content, 'returned_model': payload.get('model')}, ensure_ascii=False) + '\n')
                trace.flush()
                print(row['task_id'], apis, 'matched', len([r for r in refs if 'planner_api' in r]), flush=True)


if __name__ == '__main__':
    main()
