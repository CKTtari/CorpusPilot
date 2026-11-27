"""Execute MBPP completions in isolated processes; retain all per-task logs."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def extract_code(text, strip_lone_trailing_fence=False):
    match = re.search(r'```(?:python)?\s*\n(.*?)```', text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1)
    if strip_lone_trailing_fence and text.count('```') == 1:
        return re.sub(r'(?m)^```[ \t]*\s*\Z', '', text)
    return text


def strip_trailing_fim_marker(code):
    marker = '<|fim_middle|>'
    trimmed = code.rstrip()
    if not trimmed.endswith(marker):
        return code
    try:
        ast.parse(code)
    except SyntaxError:
        prefix = trimmed.removesuffix(marker).rstrip()
        if prefix:
            try:
                ast.parse(prefix)
            except SyntaxError:
                return code
            return prefix
    return code


def parse_worker_result(lines):
    if not lines:
        return {}
    line = lines[-1]
    start = line.rfind('{"status":')
    if start < 0:
        return {}
    try:
        result, end = json.JSONDecoder().raw_decode(line[start:])
    except json.JSONDecodeError:
        return {}
    if line[start + end:].strip() or result.get('status') not in {'passed', 'failed'}:
        return {}
    return result


def unit_case_counts(lines, expected, status):
    prefix = 'SEARCHDATA_UNIT_CASES '
    values = [json.loads(line.split(prefix, 1)[1]) for line in lines if prefix in line]
    if not values and status in {'failed', 'timeout'}:
        return {'total': expected, 'passed': 0, 'failures': 0, 'errors': 0, 'other': 0, 'not_run': expected}
    if len(values) != 1 or len(values[0]) != 4:
        raise ValueError('Expected one unittest result record')
    ran, failures, errors, other = values[0]
    if ran != expected or min(failures, errors, other) < 0 or failures + errors + other > ran:
        raise ValueError('Invalid unittest result record')
    return {'total': ran, 'passed': ran - failures - errors - other, 'failures': failures, 'errors': errors,
            'other': other, 'not_run': 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', type=Path, required=True)
    ap.add_argument('--tests', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--source-quality-check', action='store_true',
                    help='Execute source solutions with all source tests; not a model evaluation')
    ap.add_argument('--split-label', choices=['train', 'development', 'test'], default='development')
    ap.add_argument('--task-label', choices=['MBPP', 'HumanEval+', 'BigCodeBench', 'DS-1000'], default='MBPP')
    packages = ap.add_mutually_exclusive_group()
    packages.add_argument('--numpy', action='store_true', help='Load staged Linux NumPy inside the sandbox')
    packages.add_argument('--ds1000-site', type=Path, help='Load the staged DS-1000 packages')
    ap.add_argument('--no-delete-policy', action='store_true',
                    help='Block delete, rename and truncation syscalls in the sandbox process tree')
    ap.add_argument('--strip-lone-trailing-fence', action='store_true',
                    help='Supplementary protocol: remove one standalone unmatched trailing Markdown fence')
    ap.add_argument('--strip-trailing-fim-marker', action='store_true',
                    help='Supplementary protocol: remove a trailing Qwen FIM marker after valid Python')
    ap.add_argument('--cpu-seconds', type=int, default=3, choices=range(1, 16))
    ap.add_argument('--memory-mb', type=int, default=768, choices=range(256, 1537))
    ap.add_argument('--timeout', type=int, default=12, choices=range(1, 61))
    ap.add_argument('--workers', type=int, default=1, choices=range(1, 9))
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a new output directory')
    samples_bytes = args.samples.read_bytes()
    tests_bytes = args.tests.read_bytes()
    rows = [json.loads(x) for x in samples_bytes.decode('utf-8').splitlines() if x]
    test_rows = [json.loads(x) for x in tests_bytes.decode('utf-8').splitlines() if x]
    tests = {r['task_id']: r for r in test_rows}
    if not rows or len(tests) != len(test_rows) or len(rows) != len(tests) or {r['task_id'] for r in rows} != tests.keys():
        raise ValueError('Samples and tests must have identical task IDs')
    args.output.mkdir(parents=True)
    logs = args.output / 'logs'
    logs.mkdir()
    def evaluate(row):
        reference = tests[row['task_id']]
        code = extract_code(row['completion'], args.strip_lone_trailing_fence)
        original_code = code
        if args.strip_trailing_fim_marker:
            code = strip_trailing_fim_marker(code)
        if args.task_label == 'DS-1000':
            payload = {'code': reference['code_context'] + '\n__searchdata_solution = ' + repr(code),
                       'tests': reference['checks']}
        else:
            payload = {'code': reference['test_setup_code'] + '\n' + code,
                       'tests': reference['hidden_tests']}
        path = logs / f"{row['task_id']}.log"
        with path.open('xb') as output:
            try:
                sandbox = Path(__file__).resolve().parent / 'code_sandbox_run.sh'
                command = ['bash', str(sandbox)] + (['--numpy'] if args.numpy else [])
                environment = dict(os.environ, CODE_SANDBOX_CPU_SECONDS=str(args.cpu_seconds),
                                   CODE_SANDBOX_MEMORY_MB=str(args.memory_mb),
                                   CODE_SANDBOX_NO_DELETE='1' if args.no_delete_policy else '0')
                if args.ds1000_site:
                    command.append('--ds1000')
                    environment['CODE_SANDBOX_DS1000_SITE'] = str(args.ds1000_site.resolve())
                proc = subprocess.run(command,
                    input=(json.dumps(payload)+'\n').encode(), stdout=output, stderr=subprocess.STDOUT,
                    timeout=args.timeout, check=False, env=environment)
                exit_code, timed_out = proc.returncode, False
            except subprocess.TimeoutExpired:
                exit_code, timed_out = None, True
        lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
        result = parse_worker_result(lines)
        status = 'timeout' if timed_out or exit_code in (-9, -24, 137, 152) else result.get('status', 'executor_error')
        if exit_code != 0 and status == 'passed':
            status = 'executor_error'
        if (args.task_label == 'DS-1000' and status == 'passed'
                and 'SEARCHDATA_DS1000_CHECKS_COMPLETED' not in lines):
            status = 'executor_error'
        outcome = {'task_id': row['task_id'], 'status': status, 'exit_code': exit_code,
                   'reached_token_limit': bool(row.get('reached_token_limit', False)),
                   'completed_tests': result.get('completed_tests'), 'exception': result.get('exception'),
                   'message': result.get('message'), 'log': str(path)}
        if args.strip_trailing_fim_marker:
            outcome['trailing_fim_marker_stripped'] = code != original_code
        if 'unit_cases' in reference:
            outcome['unit_cases'] = unit_case_counts(lines, reference['unit_cases'], status)
        return outcome

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for outcome in pool.map(evaluate, sorted(rows, key=lambda r: r['task_id'])):
            results.append(outcome)
            if len(results) % 10 == 0:
                print(f'evaluated {len(results)}/{len(rows)}', flush=True)
    with (args.output / 'results.jsonl').open('x', encoding='utf-8') as f:
        for row in results:
            f.write(json.dumps(row)+'\n')
    counts = {s: sum(r['status'] == s for r in results) for s in sorted({r['status'] for r in results})}
    includes_public = all(t.get('public_example_count') == 1 for t in tests.values())
    report = {'tasks': len(results), 'samples_sha256': hashlib.sha256(samples_bytes).hexdigest(),
        'tests_sha256': hashlib.sha256(tests_bytes).hexdigest(),
        'counts': counts, 'pass_at_1': counts.get('passed', 0)/len(results),
        'token_limit_reached': sum(r['reached_token_limit'] for r in results),
        'cpu_seconds': args.cpu_seconds, 'memory_mb': args.memory_mb,
              'timeout_seconds': args.timeout, 'workers': args.workers,
              'numpy_enabled': args.numpy or bool(args.ds1000_site),
              'ds1000_packages': str(args.ds1000_site) if args.ds1000_site else None,
              'no_delete_policy': args.no_delete_policy,
        'strip_lone_trailing_fence': args.strip_lone_trailing_fence,
        'scope': ('Source reference quality check, not model evaluation; limited tests do not prove correctness.'
                  if args.source_quality_check else
                  f'{args.task_label} {args.split_label}, greedy one sample; '
                  + (('first assertion public; ' + ('all assertions executed' if includes_public
                                                   else 'only withheld assertions executed'))
                     if args.task_label == 'MBPP' else
                     'upstream test_execution and test_string checks' if args.task_label == 'DS-1000' else
                     'upstream unittest suite executed' if args.task_label == 'BigCodeBench' else
                     'public prompt examples, augmented test block executed')
                  + '; non-official protocol. The small test suite is not proof of general correctness.'),
        'safety': 'Local user/mount/net/PID namespaces, chroot, no capabilities, seccomp and resource limits; '
                  'not a formally verified or production sandbox. Candidate and tests share a Python '
                  'interpreter, so an adversarial candidate can tamper with the harness. '
                  'Executor failures counted separately.'}
    if args.strip_trailing_fim_marker:
        report['trailing_fim_markers_stripped'] = sum(row['trailing_fim_marker_stripped'] for row in results)
    if all('unit_cases' in row for row in results):
        cases = [row['unit_cases'] for row in results]
        report['unit_cases'] = {key: sum(counts[key] for counts in cases) for key in cases[0]}
        report['unit_case_pass_rate'] = report['unit_cases']['passed'] / report['unit_cases']['total']
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
