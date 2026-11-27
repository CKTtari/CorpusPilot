"""Execute agent-proposed queries against a configurable Stack Exchange search source."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import httpx


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--decisions', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--site', required=True, help='Stack Exchange site identifier')
    p.add_argument('--endpoint', default='https://api.stackexchange.com/2.3/search/advanced')
    p.add_argument('--max-queries', type=int, default=20)
    p.add_argument('--page-size', type=int, default=20)
    p.add_argument('--source-id', help='Only execute decisions that selected this catalog source')
    args = p.parse_args()
    if not args.endpoint.startswith('https://') or args.max_queries < 1 or not 1 <= args.page_size <= 100:
        raise ValueError('Invalid endpoint or search budget')
    with args.decisions.open(encoding='utf8') as f:
        decisions = [json.loads(line) for line in f if line.strip()]
    queries = {}
    for row in decisions:
        if args.source_id and args.source_id not in row.get('source_ids', []):
            continue
        query = row.get('search_query')
        if isinstance(query, str) and query.strip():
            queries.setdefault(query.strip(), []).append(str(row['task_id']))
    args.output.mkdir(parents=True, exist_ok=False)
    records, events, seen = [], [], set()
    with httpx.Client(timeout=45, headers={'User-Agent': 'CodeCorpusPilot/1.0'}) as client:
        for n, (query, tasks) in enumerate(list(queries.items())[:args.max_queries], 1):
            params = {'site': args.site, 'q': query, 'sort': 'relevance', 'pagesize': args.page_size, 'filter': 'withbody'}
            response = None
            for attempt in range(4):
                try:
                    response = client.get(args.endpoint, params=params)
                    if response.status_code not in (429, 500, 502, 503, 504):
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(min(2 ** attempt, 8))
            if response is None or response.status_code != 200:
                events.append({'query': query, 'task_ids': tasks, 'status': 'request_failed',
                               'http_status': response.status_code if response else None})
                continue
            raw = response.content
            (args.output / f'response-{n:03d}.json').write_bytes(raw)
            payload = response.json()
            count = 0
            for item in payload.get('items', []):
                key = item.get('question_id')
                if key is None or key in seen:
                    continue
                seen.add(key)
                records.append({'source_id': f'{args.site}-{key}', 'source_url': item.get('link'),
                                'title': item.get('title'), 'body_html': item.get('body'),
                                'license': item.get('content_license'), 'created': item.get('creation_date'),
                                'search_query': query, 'task_ids': tasks,
                                'raw_response_sha256': hashlib.sha256(raw).hexdigest()})
                count += 1
            events.append({'query': query, 'task_ids': tasks, 'status': 'ok', 'new_records': count})
            print(f'search {n}/{min(len(queries), args.max_queries)}: {count} new records', flush=True)
            time.sleep(min(payload.get('backoff', 1), 60))
    for name, rows in [('records', records), ('events', events)]:
        with (args.output / f'{name}.jsonl').open('x', encoding='utf8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
    result = {'queries_available': len(queries), 'queries_executed': len(events), 'records': len(records),
              'scope': 'Search results are candidates; relevance, license and execution suitability require subsequent checks.'}
    (args.output / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
