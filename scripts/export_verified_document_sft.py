"""Export execution-verified, training-side document repair examples."""
import argparse
import json
from collections import Counter
from pathlib import Path

def load(path):
    with path.open(encoding='utf8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    with path.open('x', encoding='utf8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')


def build_examples(candidates, checks, allow_unknown_version=False):
    by_id = {row['task_id']: row for row in checks}
    if len(by_id) != len(checks) or {r['task_id'] for r in candidates} != set(by_id):
        raise ValueError('Candidate and execution-check IDs must match uniquely')
    result, counts = [], Counter()
    for row in candidates:
        if by_id[row['task_id']]['status'] != 'passed':
            counts['execution_failed'] += 1
            continue
        if row.get('benchmark_overlap_check_status') != 'checked' or not row.get('training_query_ids'):
            counts['missing_overlap_or_demand_evidence'] += 1
            continue
        version = row.get('version_check_status', 'not_checked')
        accepted_version = version in ('checked_explicit_markers', 'runtime_minor_matches_document')
        accepted_version |= allow_unknown_version and version in ('unknown', 'not_checked')
        if not accepted_version:
            counts['unresolved_version'] += 1
            continue
        question = ('Correct the final Python expression to reproduce the expected output. '
                    'Return a complete assignment to result.\n\nSetup:\n' + row['fixture'] +
                    '\nFaulty expression:\n' + row['broken'] + '\nExpected output:\n' + row['expected'])
        result.append({'query_id': row['query_id'], 'title': '', 'question_text': question,
                       'answer_text': 'result = ' + row['correct'], 'source_url': row['source_url'],
                       'source_version': row['version'], 'raw_sha256': row['snapshot_sha256'],
                       'source_doc_id': row['doc_id'], 'training_query_ids': row['training_query_ids'],
                       'setup_source': row.get('setup_source'), 'recovered_imports': row.get('recovered_imports', []),
                       'context_blocks': row.get('context_blocks', []),
                       'version_check_status': version, 'execution_status': 'passed'})
        counts['accepted'] += 1
    return result, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', required=True, type=Path)
    parser.add_argument('--checks', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--allow-unknown-version', action='store_true')
    args = parser.parse_args()
    rows, counts = build_examples(load(args.candidates), load(args.checks), args.allow_unknown_version)
    args.output.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output / 'sft.jsonl', rows)
    (args.output / 'summary.json').write_text(json.dumps({'decisions': dict(counts)}, indent=2), encoding='utf8')
    print(json.dumps({'decisions': dict(counts)}))


if __name__ == '__main__':
    main()
