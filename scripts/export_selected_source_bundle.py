"""Export a traceable shared source bundle for CPT and task-specific SFT construction."""
import argparse
import hashlib
import json
from pathlib import Path


def read_jsonl(path):
    with path.open(encoding='utf8') as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection', required=True, type=Path, help='JSON with a selected list of source identifiers')
    p.add_argument('--pool', required=True, type=Path, help='Structured source records in JSONL')
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    selected = json.loads(args.selection.read_text(encoding='utf8'))['selected']
    if not isinstance(selected, list) or not selected or len(selected) != len(set(selected)):
        raise ValueError('Selection must contain distinct source identifiers')
    pool = read_jsonl(args.pool)
    by_id = {row['doc_id']: row for row in pool}
    if len(by_id) != len(pool) or not set(selected) <= by_id.keys():
        raise ValueError('Source identifiers must be unique and present in the pool')
    records = [by_id[x] for x in selected]
    for row in records:
        if not all(row.get(field) for field in ('text', 'source_url', 'source_version', 'raw_sha256')):
            raise ValueError(f"Missing text or source provenance for {row['doc_id']}")
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / 'sources.jsonl').open('x', encoding='utf8') as sources, (args.output / 'cpt-documents.jsonl').open('x', encoding='utf8') as cpt:
        for row in records:
            sources.write(json.dumps(row, ensure_ascii=False) + '\n')
            cpt.write(json.dumps({'source_id': row['doc_id'], 'source_url': row['source_url'],
                'source_version': row['source_version'], 'raw_sha256': row['raw_sha256'],
                'version_check_status': row.get('version_check_status', 'not_checked'),
                'benchmark_overlap_check_status': row.get('benchmark_overlap_check_status', 'not_checked'),
                'training_query_ids': row.get('training_query_ids') or [],
                'text': row['text']}, ensure_ascii=False) + '\n')
    manifest = {'selected_sources': len(records),
                'selection_sha256': hashlib.sha256(args.selection.read_bytes()).hexdigest(),
                'pool_sha256': hashlib.sha256(args.pool.read_bytes()).hexdigest(),
                'cpt': 'cpt-documents.jsonl', 'sft_source': 'sources.jsonl',
                'scope': 'Shared source export; task-specific SFT generation and execution verification are separate steps.'}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    print(json.dumps(manifest), flush=True)


if __name__ == '__main__':
    main()
