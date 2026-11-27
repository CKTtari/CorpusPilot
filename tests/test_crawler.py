import json

import httpx
import yaml

from searchdata.crawler import canonical_url, crawl, in_scope


def test_link_scope_and_canonicalization():
    assert canonical_url("https://EXAMPLE.org/docs/start#part") == "https://example.org/docs/start"
    assert not in_scope("https://example.org.evil.org/docs/", ["example.org"], ["/docs/"])
    assert not in_scope("https://example.org/docs/a.js", ["example.org"], ["/docs/"])


def test_conditional_fetch_keeps_cached_document(tmp_path):
    configuration = {
        "name": "docs",
        "seeds": ["https://example.org/docs/start"],
        "allowed_hosts": ["example.org"],
        "allowed_path_prefixes": ["/docs/"],
        "max_pages": 2,
        "delay_seconds": 0,
        "timeout_seconds": 2,
        "user_agent": "test",
    }
    path = tmp_path / "crawl.yaml"
    path.write_text(yaml.safe_dump(configuration), encoding="utf-8")
    page = (
        "<html><title>Guide</title><main><article>"
        + ("This technical guide explains batch inference configuration and memory settings. " * 20)
        + '</article></main><a href="/docs/child">Child guide</a></html>'
    )

    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(
                200, text="User-agent: *\nDisallow: /\nAllow: /docs/", request=request
            )
        if request.headers.get("if-none-match") == '"version1"':
            return httpx.Response(304, request=request)
        return httpx.Response(
            200,
            text=page,
            headers={"content-type": "text/html", "etag": '"version1"'},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = crawl(path, tmp_path / "data", client)
        second = crawl(path, tmp_path / "data", client)
    assert first["stored_documents"] == second["stored_documents"] == 2
    assert second["status_counts"] == {"not_modified": 2}
    assert first["cost"]["decoded_html_body_bytes"] > 0
    assert first["cost"]["main_text_extraction_calls"] == 2
    assert second["cost"]["decoded_html_body_bytes"] == 0
    assert second["cost"]["main_text_extraction_calls"] == 0
    records = (
        (tmp_path / "data/collections/docs/corpus.jsonl").read_text(encoding="utf-8").splitlines()
    )
    assert len(records) == 2
    assert {json.loads(row)["doc_id"] for row in records} == {
        "https://example.org/docs/start",
        "https://example.org/docs/child",
    }
    first_record = json.loads(records[0])
    assert first_record["raw_sha256"]
    assert (tmp_path / "data/collections/docs/raw" / (first_record["raw_sha256"] + ".html")).is_file()


def test_source_revisions_preserve_history_and_propagate_deletion(tmp_path):
    config = {
        "name": "revision-test", "seeds": ["https://example.org/docs/start"],
        "allowed_hosts": ["example.org"], "allowed_path_prefixes": ["/docs/"],
        "max_pages": 1, "delay_seconds": 0, "timeout_seconds": 2, "user_agent": "test",
    }
    config_path = tmp_path / "crawl.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    state = {"status": 200, "text": "Original batch inference settings. " * 40}

    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /", request=request)
        return httpx.Response(
            state["status"],
            text=f'<html><title>Guide</title><main><article>{state["text"]}</article></main></html>',
            headers={"content-type": "text/html"}, request=request,
        )

    root = tmp_path / "data"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = crawl(config_path, root, client)
        assert first["change_events"] == 1
        assert crawl(config_path, root, client)["change_events"] == 0
        state["text"] = "Updated model inference resource limits. " * 40
        assert crawl(config_path, root, client)["change_events"] == 1
        state["status"] = 500
        assert crawl(config_path, root, client)["stored_documents"] == 1
        state["status"] = 404
        deleted = crawl(config_path, root, client)
        assert deleted["stored_documents"] == 0
        assert deleted["change_events"] == 1
        assert crawl(config_path, root, client)["change_events"] == 0
        state["status"] = 200
        restored = crawl(config_path, root, client)
        assert restored["stored_documents"] == 1
    history = [json.loads(line) for line in (root / "collections/revision-test/history.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["revision"] for row in history] == [1, 2, 3, 4]
    assert [row["operation"] for row in history] == ["upsert", "upsert", "delete", "upsert"]
    assert history[0]["text"] != history[1]["text"]
    assert (root / "collections/revision-test/no-use").is_dir()
