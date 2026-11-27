from fastapi.testclient import TestClient

from searchdata.service import create_app
from searchdata.storage import write_jsonl


def test_search_exposes_source_and_full_code_without_private_storage_path(tmp_path):
    corpus = tmp_path / 'chunks.jsonl'
    write_jsonl(corpus, [
        {'doc_id': 'guide#code', 'title': 'Configuration', 'text': 'Set batch_size.\ndef run():\n    return 42',
         'source_url': 'https://example.org/config', 'heading_path': ['Configuration'],
         'source_version': None, 'raw_file': 'D:/private/location.html', 'code_blocks': 1},
        {'doc_id': 'unrelated', 'title': 'Other', 'text': 'unrelated introduction'},
    ])
    with TestClient(create_app(corpus, tokenizer_mode='code')) as client:
        health = client.get('/health').json()
        assert health['tokenizer_mode'] == 'code'
        response = client.get('/search', params={'q': 'batch size', 'limit': 1})
        assert response.status_code == 200
        hit = response.json()['hits'][0]
        assert hit['source_url'] == 'https://example.org/config'
        assert hit['source_version'] is None
        document = client.get('/document', params={'doc_id': 'guide#code'})
        assert '    return 42' in document.json()['text']
        assert 'raw_file' not in document.text
        assert client.get('/document', params={'doc_id': 'missing'}).status_code == 404


def test_search_filters_versions_before_limit_and_requires_explicit_unknowns(tmp_path):
    corpus = tmp_path / 'versions.jsonl'
    write_jsonl(corpus, [
        {'doc_id': 'v1', 'title': 'batch setting', 'text': 'batch setting', 'source_version': '1.0'},
        {'doc_id': 'v2', 'title': 'batch setting', 'text': 'batch setting', 'source_version': '2.0'},
        {'doc_id': 'unknown', 'title': 'batch setting', 'text': 'batch setting', 'source_version': None},
    ])
    with TestClient(create_app(corpus)) as client:
        response = client.get('/search', params={'q': 'batch', 'source_version': '2.0', 'limit': 1})
        assert [hit['doc_id'] for hit in response.json()['hits']] == ['v2']
        response = client.get('/search', params={'q': 'batch', 'source_version': 'missing', 'limit': 1})
        assert response.json()['hits'] == []
        response = client.get('/search', params={'q': 'batch', 'include_unknown_version': True})
        assert response.status_code == 422


def test_version_filtered_search_does_not_return_unmatched_documents(tmp_path):
    corpus = tmp_path / 'disjoint-versions.jsonl'
    write_jsonl(corpus, [
        {'doc_id': 'v1', 'title': '', 'text': 'regex syntax', 'source_version': '1.0'},
        {'doc_id': 'v2', 'title': '', 'text': 'json parsing', 'source_version': '2.0'},
    ])
    with TestClient(create_app(corpus)) as client:
        assert client.get('/search', params={'q': 'regex', 'source_version': '2.0'}).json()['hits'] == []
        matching = client.get('/search', params={'q': 'regex', 'source_version': '1.0'}).json()['hits']
        assert [hit['doc_id'] for hit in matching] == ['v1']
