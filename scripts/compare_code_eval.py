"""Paired comparison of two code-execution runs over exactly the same tasks."""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path


def compare(base, candidate, seed=42, bootstrap_samples=10000):
    def index(rows):
        result = {}
        for row in rows:
            task = row['task_id']
            if task in result:
                raise ValueError(f'Duplicate task: {task}')
            if row['status'] not in {'passed', 'failed', 'timeout'}:
                raise ValueError(f'Unresolved execution error in task {task}: {row["status"]}')
            result[task] = row
        return result

    old, new = index(base), index(candidate)
    if not old or old.keys() != new.keys():
        raise ValueError('Runs must contain the same nonempty task IDs')
    pairs = [(int(old[k]['status'] == 'passed'), int(new[k]['status'] == 'passed'))
             for k in sorted(old)]
    changes = Counter((a, b) for a, b in pairs)
    differences = [b - a for a, b in pairs]
    rng = random.Random(seed)
    n = len(pairs)
    replicates = sorted(sum(rng.choice(differences) for _ in range(n)) / n
                        for _ in range(bootstrap_samples))
    discordant = changes[(0, 1)] + changes[(1, 0)]
    exact_p = min(1.0, 2 * sum(math.comb(discordant, k) / 2**discordant
                            for k in range(min(changes[(0, 1)], changes[(1, 0)]) + 1)))
    return {'tasks': n, 'base_pass_at_1': sum(a for a, _ in pairs) / n,
            'candidate_pass_at_1': sum(b for _, b in pairs) / n,
            'difference_percentage_points': 100 * sum(differences) / n,
            'paired_bootstrap_95_interval_percentage_points': [
                100 * replicates[int(bootstrap_samples * 0.025)],
                100 * replicates[min(bootstrap_samples - 1, int(bootstrap_samples * 0.975))]],
            'improved_tasks': changes[(0, 1)], 'regressed_tasks': changes[(1, 0)],
            'both_passed': changes[(1, 1)], 'both_failed': changes[(0, 0)],
            'mcnemar_exact_two_sided_p': exact_p,
            'seed': seed, 'bootstrap_samples': bootstrap_samples,
            'interpretation': 'Exploratory paired task-level bootstrap; independent tasks are assumed. '
                              'It does not address benchmark contamination or test-suite incompleteness.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--exclude-task-id', type=int, action='append', default=[],
                        help='Explicitly documented task exclusions for a supplementary analysis')
    args = parser.parse_args()
    def read(path):
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]
    baseline, candidate = read(args.baseline), read(args.candidate)
    excluded = set(args.exclude_task_id)
    if excluded and (not excluded <= {r['task_id'] for r in baseline} or
                     not excluded <= {r['task_id'] for r in candidate}):
        raise ValueError('Excluded tasks must exist in both inputs')
    report = compare([r for r in baseline if r['task_id'] not in excluded],
                     [r for r in candidate if r['task_id'] not in excluded])
    report['excluded_task_ids'] = sorted(excluded)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
