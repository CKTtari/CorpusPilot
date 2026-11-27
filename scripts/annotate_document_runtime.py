"""Record package-version agreement between source docs and execution runtime."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from packaging.version import InvalidVersion, Version

def load(path):
    with path.open(encoding='utf8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    with path.open('x', encoding='utf8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')


def annotate(row, versions):
    result = dict(row)
    match = re.fullmatch(r'([A-Za-z0-9_]+)-(\d+(?:\.\d+)+)(?:-docs)?', row.get('version', ''))
    status, runtime = 'unknown', None
    if match:
        package, declared = match.groups()
        runtime = versions.get(package)
        if runtime:
            try:
                doc_v, runtime_v = Version(declared), Version(runtime)
                status = ('runtime_minor_matches_document' if doc_v.release[:2] == runtime_v.release[:2]
                          else 'runtime_minor_differs')
            except InvalidVersion:
                pass
    if row.get('version_check_status') == 'incompatible':
        status = 'incompatible'
    result['prior_version_check_status'] = row.get('version_check_status', 'not_checked')
    result['version_check_status'] = status
    result['execution_package_version'] = runtime
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidates', type=Path, required=True)
    p.add_argument('--versions', type=Path, required=True, help='JSON package-to-runtime-version mapping')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    versions = json.loads(args.versions.read_text(encoding='utf8'))
    rows = [annotate(row, versions) for row in load(args.candidates)]
    args.output.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output/'candidates.jsonl', rows)
    report = {'decisions': dict(Counter(r['version_check_status'] for r in rows)), 'runtime_versions': versions,
              'scope': 'Major/minor snapshot agreement is a version signal, not complete semantic compatibility proof.'}
    (args.output/'summary.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
