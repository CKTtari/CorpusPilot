"""Rank source documentation for failed *training* tasks, without test-set labels."""
import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit

from searchdata.retrieval import BM25Index, tokenize_code

STOP = {'write', 'function', 'find', 'given', 'python', 'code', 'return', 'following', 'task',
        'the', 'and', 'for', 'with', 'that', 'from', 'list', 'number', 'numbers', 'using'}


def read(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]


def main():
    parser = argparse.ArgumentParser()
    for name in ('training', 'feedback', 'chunks', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--limit', type=int, default=12)
    parser.add_argument('--offset', type=int, default=0,
                        help='Skip this many ranked training failures for a subsequent batch')
    args = parser.parse_args()
    if args.limit < 1 or args.offset < 0:
        raise ValueError('limit must be positive and offset non-negative')
    train, feedback, docs = map(read, (args.training, args.feedback, args.chunks))
    by_id = {row['task_id']: row for row in train}
    feedback_by_id = {row['task_id']: row for row in feedback}
    doc_by_id = {row['doc_id']: row for row in docs}
    if len(by_id) != len(train) or len(feedback_by_id) != len(feedback) or len(doc_by_id) != len(docs):
        raise ValueError('Duplicate IDs')
    if not set(by_id) <= set(feedback_by_id):
        raise ValueError('Training feedback missing')
    index = BM25Index(docs, tokenizer_mode='code')
    groups = defaultdict(list)
    for task_id, source in by_id.items():
        feedback_row = feedback_by_id[task_id]
        if feedback_row['status'] != 'failed' or feedback_row.get('reached_token_limit'):
            continue
        question = source['question_text'].split('Example expected behavior:')[0]
        terms = [word for word in tokenize_code(question) if len(word) > 2 and word not in STOP]
        if not terms:
            continue
        hits = [hit for hit in index.search(' '.join(terms), limit=3) if hit['score'] > 0]
        if not hits:
            continue
        refs = [{'doc_id': hit['doc_id'], 'source_url': doc_by_id[hit['doc_id']]['source_url'],
                 'score': hit['score'], 'text': doc_by_id[hit['doc_id']]['text']}
                for hit in hits]
        domain = Path(urlsplit(refs[0]['source_url']).path).stem
        groups[domain].append({'task_id': task_id, 'query_id': source['query_id'],
            'question_text': source['question_text'], 'feedback_exception': feedback_row.get('exception'),
            'search_query': ' '.join(terms), 'contexts': refs, 'search_score_per_term': refs[0]['score'] / len(terms)})
    for values in groups.values():
        values.sort(key=lambda row: (-row['search_score_per_term'], row['task_id']))
    ranked = []
    for offset in range(max((len(x) for x in groups.values()), default=0)):
        for group in sorted(groups):
            if offset < len(groups[group]) and len(ranked) < args.offset + args.limit:
                ranked.append(groups[group][offset])
        if len(ranked) >= args.offset + args.limit:
            break
    selected = ranked[args.offset:args.offset + args.limit]
    if len(selected) != args.limit:
        raise ValueError('Insufficient distinct failures')
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / 'plan.jsonl').open('x', encoding='utf-8') as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    report = {'selected': len(selected), 'offset': args.offset,
              'available_by_top_source': {k: len(v) for k, v in groups.items()},
              'train_sha256': hashlib.sha256(args.training.read_bytes()).hexdigest(),
              'feedback_sha256': hashlib.sha256(args.feedback.read_bytes()).hexdigest(),
              'chunks_sha256': hashlib.sha256(args.chunks.read_bytes()).hexdigest(),
              'scope': 'Only training task prompts and failures; BM25 relevance is unverified. '
                       'No development or test solutions or assertions are exposed.'}
    with (args.output / 'summary.json').open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
