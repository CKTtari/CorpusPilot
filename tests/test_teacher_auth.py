import httpx
import pytest

from searchdata.teacher import TeacherClient, split_prompt_items


def test_request_batches_keep_oversized_items_intact():
    items = [{'id': 'a', 'text': 'x' * 40}, {'id': 'b', 'text': 'y' * 300}, {'id': 'c', 'text': 'z' * 40}]
    parts = split_prompt_items(items, 100)
    assert [item for part in parts for item in part] == items
    assert parts[1] == [items[1]]


def test_configured_header_and_user_only_mode(tmp_path, monkeypatch):
    monkeypatch.setenv('TEACHER_API_BASE', 'https://example.test/v1')
    monkeypatch.setenv('TEACHER_MODEL', 'example-model')
    monkeypatch.setenv('TEACHER_API_KEY', 'test-only-key')
    monkeypatch.setenv('TEACHER_AUTH_HEADER', 'x-api-key')
    monkeypatch.setenv('TEACHER_MESSAGE_MODE', 'user_only')
    monkeypatch.setenv('TEACHER_MAX_TOKENS', '2000')
    monkeypatch.setenv('TEACHER_THINKING', 'enabled')
    monkeypatch.setenv('TEACHER_REASONING_EFFORT', 'low')

    def handler(request):
        import json
        body = json.loads(request.content)
        assert request.headers['x-api-key'] == 'test-only-key'
        assert 'authorization' not in request.headers
        assert len(body['messages']) == 1 and body['messages'][0]['role'] == 'user'
        assert body['max_tokens'] == 2000
        assert body['thinking'] == {'type': 'enabled'}
        assert body['reasoning_effort'] == 'low'
        return httpx.Response(200, json={'choices': [{'message': {'content': '{"ok":true}'},
                                                       'finish_reason': 'stop'}]})
    client = TeacherClient(tmp_path, max_calls=1, transport=httpx.MockTransport(handler))
    try:
        assert client.ask({'task': 'test'}) == {'ok': True}
    finally:
        client.close()


def test_truncated_response_is_retried_with_more_output_tokens(tmp_path, monkeypatch):
    import json
    monkeypatch.setenv('TEACHER_API_BASE', 'https://example.test/v1')
    monkeypatch.setenv('TEACHER_MODEL', 'example-model')
    monkeypatch.setenv('TEACHER_API_KEY', 'test-only-key')
    monkeypatch.setenv('TEACHER_MAX_TOKENS', '2000')
    budgets = []

    def handler(request):
        budgets.append(json.loads(request.content)['max_tokens'])
        if len(budgets) == 1:
            return httpx.Response(200, json={'choices': [{'message': {'content': '{"ok":'}, 'finish_reason': 'length'}]})
        return httpx.Response(200, json={'choices': [{'message': {'content': '{"ok":true}'}, 'finish_reason': 'stop'}]})

    client = TeacherClient(tmp_path, max_calls=2, transport=httpx.MockTransport(handler))
    try:
        assert client.ask({'task': 'test'}) == {'ok': True}
        assert budgets == [2000, 4000]
    finally:
        client.close()


def test_transient_errors_retry_and_auth_errors_do_not(tmp_path, monkeypatch):
    monkeypatch.setenv('TEACHER_API_BASE', 'https://example.test/v1')
    monkeypatch.setenv('TEACHER_MODEL', 'example-model')
    monkeypatch.setenv('TEACHER_API_KEY', 'test-only-key')
    delays = []
    monkeypatch.setattr('searchdata.teacher.time.sleep', delays.append)
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ReadTimeout('temporary', request=request)
        if len(calls) == 2:
            return httpx.Response(429, headers={'Retry-After': '3'})
        return httpx.Response(200, json={'choices': [{'message': {'content': '{"ok":true}'}, 'finish_reason': 'stop'}]})

    client = TeacherClient(tmp_path / 'retry', max_calls=4, transport=httpx.MockTransport(handler))
    try:
        assert client.ask({'task': 'test'}) == {'ok': True}
        assert len(calls) == 3
        assert delays == [1, 3]
    finally:
        client.close()


def test_invalid_json_response_retried(tmp_path, monkeypatch):
    monkeypatch.setenv('TEACHER_API_BASE', 'https://example.test/v1')
    monkeypatch.setenv('TEACHER_MODEL', 'example-model')
    monkeypatch.setenv('TEACHER_API_KEY', 'test-only-key')
    responses = iter(['not-json', '{"ok": true}'])

    def handler(request):
        return httpx.Response(200, json={'choices': [{'message': {'content': next(responses)}, 'finish_reason': 'stop'}]})

    client = TeacherClient(tmp_path, max_calls=2, transport=httpx.MockTransport(handler))
    try:
        assert client.ask({'task': 'test'}) == {'ok': True}
        assert client.calls == 2
    finally:
        client.close()


def test_malformed_response_envelope_retried(tmp_path, monkeypatch):
    monkeypatch.setenv('TEACHER_API_BASE', 'https://example.test/v1')
    monkeypatch.setenv('TEACHER_MODEL', 'example-model')
    monkeypatch.setenv('TEACHER_API_KEY', 'test-only-key')
    responses = iter([{'unexpected': []}, {'choices': [{'message': {'content': '{"ok": true}'}, 'finish_reason': 'stop'}]}])
    client = TeacherClient(tmp_path, max_calls=2, transport=httpx.MockTransport(lambda request: httpx.Response(200, json=next(responses))))
    try:
        assert client.ask({'task': 'test'}) == {'ok': True}
        assert client.calls == 2
    finally:
        client.close()

def test_auth_error_is_not_retried(tmp_path, monkeypatch):
    monkeypatch.setenv('TEACHER_API_BASE', 'https://example.test/v1')
    monkeypatch.setenv('TEACHER_MODEL', 'example-model')
    monkeypatch.setenv('TEACHER_API_KEY', 'test-only-key')
    failed = []
    def auth_failure(request):
        failed.append(request)
        return httpx.Response(401)
    client = TeacherClient(tmp_path / 'auth', max_calls=4, transport=httpx.MockTransport(auth_failure))
    try:
        with pytest.raises(ValueError, match='401'):
            client.ask({'task': 'test'})
        assert len(failed) == 1
    finally:
        client.close()
