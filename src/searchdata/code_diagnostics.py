"""Distinguish missing corpus, missed retrieval and missed ranking using known judgments."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from searchdata.storage import read_jsonl, utc_now, write_json, write_jsonl


def diagnose(documents, candidates, rankings, depth=50):
    doc_ids={row.get('doc_id',row.get('_id')) for row in documents}
    if None in doc_ids or len(doc_ids)!=len(documents):
        raise ValueError('Corpus document identifiers must be present and unique')
    by_query={row['query_id']:row for row in rankings}
    if len(by_query)!=len(rankings) or len({row['query_id'] for row in candidates})!=len(candidates):
        raise ValueError('Duplicate query identifier')
    if set(by_query)!={row['query_id'] for row in candidates}:
        raise ValueError('Candidate and ranking queries must match')
    rows=[]
    for query in candidates:
        result=by_query[query['query_id']]
        original=query['ids']
        ordered=result['ids']
        if len(original)!=len(set(original)) or set(original[:depth])!=set(ordered[:depth]) or original[depth:]!=ordered[depth:]:
            raise ValueError('Reranking must preserve the same candidate pool and tail')
        if not set(original).issubset(doc_ids):
            raise ValueError('A retrieved candidate is missing from the corpus')
        positives=set(query.get('positive_ids') or ([query['positive_id']] if query.get('positive_id') is not None else []))
        if not positives or None in positives:
            raise ValueError('Known positive judgments are required')
        in_corpus=positives & doc_ids
        if not in_corpus:
            category='known_support_missing_from_corpus'
        elif not (in_corpus & set(original[:depth])):
            category='known_support_missed_by_retrieval'
        elif not ordered or ordered[0] not in positives:
            category='known_support_not_ranked_first'
        else:
            category='known_support_ranked_first'
        rows.append({'query_id':query['query_id'],'repository':query.get('repository'),
                     'category':category,'known_positives_in_corpus':len(in_corpus),
                     'known_positives_in_candidates':len(in_corpus & set(original[:depth]))})
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--corpus',type=Path,required=True)
    parser.add_argument('--candidates',type=Path,required=True)
    parser.add_argument('--rankings',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--depth',type=int,default=50)
    args=parser.parse_args()
    if args.depth<1:
        raise ValueError('Depth must be positive')
    rows=diagnose(list(read_jsonl(args.corpus)),list(read_jsonl(args.candidates)),
                  list(read_jsonl(args.rankings)),args.depth)
    counts=Counter(row['category'] for row in rows)
    write_jsonl(args.output/'per_query.jsonl',rows)
    write_json(args.output/'summary.json',{'created_at':utc_now(),'queries':len(rows),'depth':args.depth,
        'counts':dict(counts),'scope':'Offline attribution against known source-function associations, not live OOD detection.',
        'limitation':'Unjudged equivalent functions may be relevant; absence of a known positive is not proof that no valid support exists.',
        'interpretation':{'known_support_missing_from_corpus':'Consider collection or source coverage.',
            'known_support_missed_by_retrieval':'Investigate indexing and candidate retrieval before acquiring more documents.',
            'known_support_not_ranked_first':'Investigate ranking, ambiguous labels and model input context.',
            'known_support_ranked_first':'Known source function appears first.'}})
    print(dict(counts),flush=True)


if __name__=='__main__':
    main()
