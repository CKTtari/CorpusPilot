"""Verify the additional queries are distinct from previously evaluated repositories."""
from __future__ import annotations

from pathlib import Path

from searchdata.code_protocol import digest
from searchdata.storage import read_jsonl, write_json


def main():
    root=Path('data/benchmarks/codesearchnet-python')
    replica=Path('data/benchmarks/codesearchnet-python-replication')
    new=list(read_jsonl(replica/'test/queries.jsonl'))
    old=list(read_jsonl(root/'test/queries.jsonl'))
    train={r['repository'] for r in read_jsonl(root/'train/corpus.jsonl')}
    validation={r['repository'] for r in read_jsonl(root/'validation/corpus.jsonl')}
    repos={q['repository'] for q in new}
    checks={'new_queries':len(new),'distinct_query_ids':len({q['query_id'] for q in new}),
        'new_query_repositories':len(repos),'overlap_primary_query_repositories':len(repos & {q['repository'] for q in old}),
        'overlap_primary_query_texts':len({q['query'].casefold() for q in new}&{q['query'].casefold() for q in old}),
        'overlap_training_repositories':len(repos&train),'overlap_validation_repositories':len(repos&validation),
        'candidate_corpus_is_shared_with_primary_test':digest(root/'test/corpus.jsonl')==digest(replica/'test/corpus.jsonl')}
    overlap=['overlap_primary_query_repositories','overlap_primary_query_texts','overlap_training_repositories','overlap_validation_repositories']
    if checks['distinct_query_ids']!=len(new) or not checks['candidate_corpus_is_shared_with_primary_test'] or any(checks[k] for k in overlap):
        raise ValueError(f'Replication data isolation failed: {checks}')
    write_json(Path('runs/code-replication/selection-audit.json'),checks)
    print(checks,flush=True)


if __name__=='__main__':
    main()
