"""Run real Scrapy collection with immutable raw responses and structured outputs."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from uuid import uuid4

import yaml

from searchdata.crawler import canonical_url, in_scope
from searchdata.storage import read_jsonl, utc_now, write_json, write_jsonl
from searchdata.structured import PARSER_VERSION, chunk_document, extract_document


def reserve_page(url: str, reserved: set[str], limit: int) -> bool:
    """Count a page once while allowing its retries through the downloader."""
    url = canonical_url(url)
    if url in reserved:
        return True
    if len(reserved) >= limit:
        return False
    reserved.add(url)
    return True


def crawl_structured(config_path: Path, root: Path) -> dict:
    import scrapy
    from scrapy.crawler import CrawlerProcess
    from scrapy.exceptions import CloseSpider

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    extractor = config.get("extractor", "structured")
    if extractor not in {"structured", "markdownify"}:
        raise ValueError("Unknown extractor")
    if extractor == "markdownify":
        from searchdata.markdown_extraction import PARSER_VERSION as markdown_parser_version, extract_markdown_document
        extract_page = extract_markdown_document
        parser_version = markdown_parser_version
    else:
        extract_page = extract_document
        parser_version = PARSER_VERSION
    if not re.fullmatch(r"[\w-]+", config["name"]):
        raise ValueError("Invalid collection name")
    max_pages = int(config["max_pages"])
    if max_pages < 1 or float(config["delay_seconds"]) < 0:
        raise ValueError("Invalid crawl limits")
    collection = root / "collections" / config["name"]
    collection.mkdir(parents=True, exist_ok=True)
    run_id = utc_now().replace(":", "-") + "-" + uuid4().hex[:8]
    raw_root = collection / "raw" / run_id
    raw_root.mkdir(parents=True)
    path = collection / "corpus.jsonl"
    current = {row["doc_id"]: row for row in read_jsonl(path)} if path.exists() else {}
    events, revisions = [], []
    counts = {"responses": 0, "page_requests": 0}
    reserved_pages: set[str] = set()

    class PageBudget:
        def process_request(self, request, spider):
            # robots.txt is counted by downloader stats, but has its own scope policy.
            if request.meta.get("dont_obey_robotstxt"):
                return None
            if not in_scope(request.url, config["allowed_hosts"], config["allowed_path_prefixes"]):
                from scrapy.exceptions import IgnoreRequest
                request.meta["searchdata_ignore_reason"] = "out_of_scope_request_blocked"
                raise IgnoreRequest("Request left configured collection scope")
            if not reserve_page(request.url, reserved_pages, max_pages):
                from scrapy.exceptions import IgnoreRequest
                request.meta["searchdata_ignore_reason"] = "budget_not_scheduled"
                raise IgnoreRequest("Page request budget reached")
            counts["page_requests"] = len(reserved_pages)
            if config.get("conditional_requests", False):
                url = canonical_url(request.url)
                if request.meta.get("searchdata_validator_url") != url:
                    if request.meta.pop("searchdata_validator_url", None):
                        request.headers.pop(b"If-None-Match", None)
                        request.headers.pop(b"If-Modified-Since", None)
                    previous = current.get(url, {})
                    validators = previous.get("http_validators", {})
                    if (validators and previous.get("parser_version") == parser_version and
                            previous.get("source_version") == config.get("source_version") and
                            Path(previous["raw_file"]).is_file()):
                        expected_hash = previous.get("raw_sha256")
                        if expected_hash and hashlib.sha256(Path(previous["raw_file"]).read_bytes()).hexdigest() != expected_hash:
                            return None
                        if validators.get("etag"):
                            request.headers[b"If-None-Match"] = validators["etag"].encode("latin-1")
                        if validators.get("last_modified"):
                            request.headers[b"If-Modified-Since"] = validators["last_modified"].encode("latin-1")
                        request.meta["handle_httpstatus_list"] = [304]
                        request.meta["searchdata_validator_url"] = url
            return None

    class TechnicalSpider(scrapy.Spider):
        name = "searchdata_structured"
        allowed_domains = config["allowed_hosts"]

        async def start(self):
            for seed in config["seeds"]:
                url = canonical_url(seed)
                if in_scope(url, config["allowed_hosts"], config["allowed_path_prefixes"]):
                    # Under a bounded request budget, seeds must be scheduled before
                    # navigation links discovered while async start is still yielding.
                    yield scrapy.Request(url, callback=self.parse_page, errback=self.failed, priority=100)

        def failed(self, failure):
            events.append({"url": failure.request.url,
                           "status": failure.request.meta.get("searchdata_ignore_reason", "failed"),
                           "error": str(failure.value),
                           "fetched_at": utc_now()})

        def parse_page(self, response):
            counts["responses"] += 1
            event = {"url": response.url, "status": "received", "http_status": response.status,
                     "decoded_body_bytes": len(response.body), "fetched_at": utc_now()}
            if not in_scope(response.url, config["allowed_hosts"], config["allowed_path_prefixes"]):
                event["status"] = "out_of_scope_redirect"
                events.append(event)
                return
            if response.status == 304:
                url = canonical_url(response.url)
                previous = current.get(url)
                if not previous or response.meta.get("searchdata_validator_url") != url:
                    event["status"] = "unmatched_not_modified"
                    events.append(event)
                    return
                snapshot = Path(previous["raw_file"])
                payload = snapshot.read_bytes()
                digest = hashlib.sha256(payload).hexdigest()
                if previous.get("raw_sha256", digest) != digest:
                    event["status"] = "corrupt_previous_snapshot"
                    events.append(event)
                    return
                event.update(status="not_modified", referenced_raw_file=str(snapshot), raw_sha256=digest)
                events.append(event)
                yield from self.follow_links(scrapy.http.HtmlResponse(response.url, body=payload, encoding="utf-8"))
                return
            if "html" not in response.headers.get("Content-Type", b"").decode().lower():
                event["status"] = "not_html"
                events.append(event)
                return
            raw_path = raw_root / (hashlib.sha256(response.url.encode()).hexdigest() + ".html")
            raw_path.write_bytes(response.body)
            try:
                payload = extract_page(response.text, canonical_url(response.url), config.get("source_version"))
            except ValueError as exc:
                event.update(status="extraction_failed", error=str(exc))
                events.append(event)
                return
            signature = hashlib.sha256(json.dumps({key: payload[key] for key in
                ["title", "text", "source_version", "parser_version"]}, sort_keys=True).encode()).hexdigest()
            previous = current.get(payload["doc_id"])
            changed = not previous or previous.get("content_hash") != signature
            digest = hashlib.sha256(response.body).hexdigest()
            validators = {name: response.headers[header].decode("latin-1") for name, header in
                          (("etag", b"ETag"), ("last_modified", b"Last-Modified")) if header in response.headers}
            if changed:
                payload.update(source=config["name"], fetched_at=event["fetched_at"], content_hash=signature,
                               revision=(previous or {}).get("revision", 0) + 1, operation="upsert",
                               license="Check upstream before redistribution")
            else:
                payload = {**previous}
            payload.update(raw_file=str(raw_path.resolve()), raw_sha256=digest, raw_run_id=run_id,
                           raw_fetched_at=event["fetched_at"], http_validators=validators)
            current[payload["doc_id"]] = payload
            if changed:
                revisions.append(payload)
            event.update(status="updated" if changed else "unchanged", code_blocks=payload["code_blocks"],
                         table_blocks=payload["table_blocks"], raw_file=str(raw_path.resolve()), raw_sha256=digest)
            events.append(event)
            yield from self.follow_links(response)
            if counts["responses"] >= max_pages:
                raise CloseSpider("Page response budget reached")

        def follow_links(self, response):
            # Scrapy treats DEPTH_LIMIT=0 as unlimited, while this project's
            # zero-depth configuration means fetch the supplied seeds only.
            if int(config.get('max_depth', 3)) == 0:
                return
            for href in response.css("a::attr(href)").getall():
                url = canonical_url(response.urljoin(href))
                if in_scope(url, config["allowed_hosts"], config["allowed_path_prefixes"]):
                    yield scrapy.Request(url, callback=self.parse_page, errback=self.failed,
                                         meta={"discovered_from": response.url})

    process = CrawlerProcess(settings={
        "USER_AGENT": config["user_agent"], "ROBOTSTXT_OBEY": True,
        "CONCURRENT_REQUESTS": 2, "CONCURRENT_REQUESTS_PER_DOMAIN": 2,
        "DOWNLOAD_DELAY": float(config["delay_seconds"]), "DOWNLOAD_DELAY_JITTER": 0,
        "DOWNLOAD_TIMEOUT": float(config["timeout_seconds"]), "RETRY_TIMES": 1,
        "AUTOTHROTTLE_ENABLED": bool(config.get("autothrottle", True)),
        "AUTOTHROTTLE_START_DELAY": max(float(config["delay_seconds"]), 0.8),
        "AUTOTHROTTLE_TARGET_CONCURRENCY": float(config.get("target_concurrency", 1.0)),
        "AUTOTHROTTLE_MAX_DELAY": float(config.get("max_delay_seconds", 60)),
        "LOG_LEVEL": "WARNING", "TELNETCONSOLE_ENABLED": False,
        "REMOTE_CONTROL_ENABLED": False,
        "REMOTE_CONTROL_JOBS_DIR": str((collection / "remote-jobs").resolve()),
        "DEPTH_LIMIT": int(config.get("max_depth", 3)),
        "SCHEDULER_MEMORY_QUEUE": "scrapy.squeues.FifoMemoryQueue",
        "DOWNLOADER_MIDDLEWARES": {PageBudget: 450},
    })
    crawler = process.create_crawler(TechnicalSpider)
    process.crawl(crawler)
    process.start()
    ordered = [current[key] for key in sorted(current)]
    write_jsonl(path, ordered)
    write_jsonl(collection / "chunks.jsonl", (chunk for doc in ordered for chunk in chunk_document(doc)))
    write_jsonl(collection / "updates" / f"{run_id}.jsonl", revisions)
    write_jsonl(collection / "events" / f"{run_id}.jsonl", events)
    write_jsonl(collection / "baseline.jsonl", baseline_documents(ordered))
    stats = crawler.stats.get_stats()
    summary = {"created_at": utc_now(), "collection": config["name"], "run_id": run_id,
               "documents": len(ordered), "changed_documents": len(revisions),
               "chunks": sum(1 for _ in read_jsonl(collection / "chunks.jsonl")),
               "pages_with_code": sum(doc["code_blocks"] > 0 for doc in ordered),
               "code_blocks": sum(doc["code_blocks"] for doc in ordered),
               "page_requests": counts["page_requests"],
               "conditional_requests_enabled": bool(config.get("conditional_requests", False)),
               "decoded_response_body_bytes": sum(e.get("decoded_body_bytes", 0) for e in events),
               "actual_http_requests_including_robots_and_retries": stats.get("downloader/request_count", 0),
               "statuses": {status: sum(e["status"] == status for e in events)
                            for status in sorted({e["status"] for e in events})},
               "scope": "Real Scrapy crawl; extraction statistics are not manual quality scores. Current pages, not historic benchmark snapshots.",
               "source_version": config.get("source_version"),
               "version_policy": "Unknown unless explicitly supplied; current URL does not prove package version."}
    write_json(collection / "latest_crawl.json", summary)
    return summary


def baseline_documents(documents: list[dict]):
    import trafilatura
    for doc in documents:
        raw = Path(doc["raw_file"]).read_text(encoding="utf-8", errors="replace")
        text = trafilatura.extract(raw, include_comments=False, include_tables=True) or ""
        yield {"doc_id": doc["doc_id"], "title": doc["title"], "text": text,
               "source_url": doc["source_url"], "raw_file": doc["raw_file"],
               "extraction": "trafilatura baseline; identical captured response"}
