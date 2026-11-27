"""Dispatch catalog-selected documentation sources to feedback-driven crawl rounds."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path


def read_jsonl(path):
    with path.open(encoding='utf8') as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--failures', type=Path, required=True)
    p.add_argument('--decisions', type=Path, required=True)
    p.add_argument('--catalog', type=Path, required=True)
    p.add_argument('--env', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--rounds', type=int, default=2)
    p.add_argument('--pages-per-round', type=int, default=2)
    p.add_argument('--existing-chunks', type=Path, action='append', default=[])
    args = p.parse_args()
    failures = {str(x['task_id']): x for x in read_jsonl(args.failures)}
    decisions = read_jsonl(args.decisions)
    catalog = {x['id']: x for x in json.loads(args.catalog.read_text(encoding='utf8'))['sources']}
    if len(failures) != len(read_jsonl(args.failures)):
        raise ValueError('Task IDs must be unique')
    args.output.mkdir(parents=True, exist_ok=False)
    attempts = []
    for source_id, source in catalog.items():
        if not re.fullmatch(r'[A-Za-z0-9_-]+', source_id):
            raise ValueError('Catalog source IDs must use letters, digits, underscores or hyphens')
        linked = [x for x in decisions if source_id in x.get('source_ids', []) and
                  x.get('source_version_checks', {}).get(source_id, {}).get('status') != 'incompatible']
        if not linked:
            continue
        if source.get('kind') != 'documentation':
            continue
        required = ('source_host', 'source_prefix', 'inventory_url', 'source_version', 'domain_description')
        if not all(source.get(k) for k in required):
            attempts.append({'source_id': source_id, 'status': 'adapter_not_configured', 'linked_tasks': len(linked)})
            continue
        plan_path = args.output / f'{source_id}-plan.jsonl'
        with plan_path.open('x', encoding='utf8') as f:
            for decision in linked:
                row = failures.get(str(decision['task_id']))
                if row is None:
                    raise ValueError('Source decision references unknown task')
                f.write(json.dumps({'task_id': row['task_id'], 'question_text': row.get('question_text') or row.get('prompt') or '',
                    'feedback_exception': row.get('feedback_exception') or row.get('exception'),
                    'feedback_message': row.get('feedback_message'), 'model_completion': row.get('model_completion'),
                    'reached_token_limit': bool(row.get('reached_token_limit', False)), 'contexts': []}, ensure_ascii=False) + '\n')
        namespace = hashlib.sha256(str(args.output.resolve()).encode('utf8')).hexdigest()[:12]
        output = args.output / f'{source_id}-{namespace}-crawl'
        command = [sys.executable, '-B', 'scripts/run_feedback_crawl.py', '--plan', str(plan_path), '--run', str(output),
                   '--data-root', str(args.data_root), '--rounds', str(args.rounds), '--pages-per-round', str(args.pages_per_round),
                   '--env', str(args.env), '--discover-inventory', '--source-host', source['source_host'],
                   '--source-prefix', source['source_prefix'], '--inventory-url', source['inventory_url'],
                   '--source-version', source['source_version'], '--domain-description', source['domain_description']]
        for existing in args.existing_chunks:
            command += ['--existing-chunks', str(existing)]
        print(f'Running source {source_id} for {len(linked)} failures', flush=True)
        code = subprocess.run(command).returncode
        attempts.append({'source_id': source_id, 'status': 'completed' if code == 0 else 'failed',
                         'exit_code': code, 'linked_tasks': len(linked), 'output': str(output)})
    report = {'source_attempts': attempts, 'scope': 'Model-selected configured sources. Unsupported sources are recorded; catalog discovery and SFT generation are separate.'}
    (args.output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if any(item['status'] == 'failed' for item in attempts):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
