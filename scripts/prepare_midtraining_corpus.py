"""Prepare repository-split code and public general text for bounded CLM experiments."""
import argparse
import ast
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

TOKEN = re.compile(r'[A-Za-z_]\w*|\d+|[^\w\s]', re.UNICODE)


def read(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s]


def grams(text, size=13):
    tokens = TOKEN.findall(text)
    return {tuple(tokens[i:i + size]) for i in range(max(0, len(tokens) - size + 1))}


def split_repo(repo):
    bucket = int.from_bytes(hashlib.sha256(repo.casefold().encode()).digest()[:8], 'big') % 100
    return 'validation' if bucket < 10 else 'train'


def write(path, rows):
    with path.open('x', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--code-root', type=Path, required=True)
    p.add_argument('--wiki-root', type=Path, required=True)
    p.add_argument('--mbpp-root', type=Path, required=True)
    p.add_argument('--humaneval', type=Path, required=True)
    p.add_argument('--bigcode', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    code = read(args.code_root / 'train/corpus.jsonl')
    holdout_repos = {r['repository'].casefold() for split in ('test', 'validation')
                     for r in read(args.code_root / split / 'corpus.jsonl')}
    references = []
    for split in ('validation', 'test'):
        references += [r['code'] for r in pq.read_table(args.mbpp_root / (split + '.parquet'), columns=['code']).to_pylist()]
    references += [r['canonical_solution'] for r in pq.read_table(args.humaneval, columns=['canonical_solution']).to_pylist()]
    references += [r['canonical_solution'] for r in pq.read_table(args.bigcode, columns=['canonical_solution']).to_pylist()]
    reference_grams = defaultdict(list)
    for ref_id, text in enumerate(references):
        if isinstance(text, str):
            for gram in grams(text):
                reference_grams[gram].append(ref_id)
    output = {'train': [], 'validation': []}
    seen, counts, excluded = set(), Counter(), []
    for row in sorted(code, key=lambda r: r['doc_id']):
        text, repo = row.get('text') or '', row.get('repository') or ''
        reason = None
        if not repo or repo.casefold() in holdout_repos:
            reason = 'missing_or_holdout_repository'
        elif not 80 <= len(text) <= 20000:
            reason = 'outside_character_bounds'
        else:
            try:
                ast.parse(text)
            except SyntaxError:
                reason = 'invalid_python'
        digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
        if reason is None and digest in seen:
            reason = 'duplicate_code'
        if reason is None:
            # Require repeated evidence against one reference, rather than
            # aggregating common idioms across unrelated benchmark problems.
            overlap = Counter(ref_id for gram in grams(text) for ref_id in reference_grams.get(gram, ()))
            if overlap and max(overlap.values()) >= 3:
                reason = 'benchmark_ngram_overlap'
        if reason:
            counts[reason] += 1
            excluded.append({'doc_id': row['doc_id'], 'reason': reason})
            continue
        seen.add(digest)
        split = split_repo(repo)
        output[split].append({'doc_id': row['doc_id'], 'repository': repo, 'source_url': row.get('source_url'),
                              'text': text, 'sha256': digest, 'license': 'original repository license'})
        counts['code_' + split] += 1
    if {r['repository'].casefold() for r in output['train']} & {r['repository'].casefold() for r in output['validation']}:
        raise ValueError('Repository split overlaps')
    wiki = {}
    for split in ('validation', 'train'):
        rows = pq.read_table(args.wiki_root / (split + '.parquet'), columns=['text']).to_pylist()
        wiki[split] = [{'doc_id': f'wikitext-{split}-{i}', 'source_url':
                        'https://huggingface.co/datasets/Salesforce/wikitext', 'text': r['text'].strip()}
                       for i, r in enumerate(rows) if r.get('text') and len(r['text'].strip()) >= 100]
        if split == 'train':
            validation_text = {r['text'] for r in wiki['validation']}
            previous = len(wiki[split])
            wiki[split] = [r for r in wiki[split] if r['text'] not in validation_text]
            counts['wiki_train_exact_validation_overlap'] = previous - len(wiki[split])
        counts['wiki_' + split] = len(wiki[split])
    if not all(output.values()) or not all(wiki.values()):
        raise ValueError('Empty corpus')
    args.output.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for split in ('train', 'validation'):
        hashes['code_' + split] = write(args.output / f'code-{split}.jsonl', output[split])
        hashes['wiki_' + split] = write(args.output / f'wiki-{split}.jsonl', wiki[split])
    hashes['excluded'] = write(args.output / 'excluded.jsonl', excluded)
    summary = {'source_code_documents': len(code), 'counts': dict(counts), 'sha256': hashes,
               'heldout_reference_count': len(references), 'heldout_13grams': len(reference_grams),
               'repository_split': 'SHA256(casefold(repository)) mod 100: 0..9 validation, others train',
               'contamination_check': 'Exclude 3+ distinct shared 13-token windows with one MBPP validation/test, '
                                      'HumanEval+ or BigCodeBench reference solution; heuristic only.',
               'code_license': 'Original repository licenses apply; no raw code redistribution.',
               'wiki_license': 'CC-BY-SA-3.0 and GFDL; see dataset card.',
               'scope': 'Previously derived 9,933 CodeSearchNet training functions and public WikiText-2. '
                        'General text is not the base model pretraining corpus.'}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
