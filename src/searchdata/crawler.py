from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from collections import deque
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlsplit, urlunsplit

import httpx
import trafilatura
import yaml
from lxml import html
from protego import Protego

from searchdata.storage import utc_now, write_json, write_jsonl


def canonical_url(value: str) -> str:
    value, _ = urldefrag(value)
    parsed = urlsplit(value)
    return urlunsplit(
        (parsed.scheme.lower(), parsed.netloc.lower(), parsed.path or "/", parsed.query, "")
    )


def in_scope(url: str, hosts: list[str], prefixes: list[str]) -> bool:
    parsed = urlsplit(url)
    return (
        parsed.scheme in {"https", "http"}
        and parsed.hostname in hosts
        and any(parsed.path.startswith(prefix) for prefix in prefixes)
        and not re.search(r"\.(png|jpe?g|gif|svg|zip|pdf|css|js|woff2?)$", parsed.path, re.I)
    )


def crawl(config_path: Path, root: Path, client: httpx.Client | None = None) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    name = config["name"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Collection name must contain letters, digits, underscores or hyphens")
    max_pages = int(config["max_pages"])
    if max_pages < 1 or float(config["delay_seconds"]) < 0:
        raise ValueError("Invalid crawl budget or delay")
    collection = root / "collections" / name
    collection.mkdir(parents=True, exist_ok=True)
    raw_root = collection / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(collection / "crawl.sqlite")
    connection.execute("""CREATE TABLE IF NOT EXISTS pages (
        url TEXT PRIMARY KEY, etag TEXT, modified TEXT, content_hash TEXT, payload TEXT
    )""")
    connection.execute("""CREATE TABLE IF NOT EXISTS changes (
        sequence INTEGER PRIMARY KEY AUTOINCREMENT,
        doc_id TEXT NOT NULL, revision INTEGER NOT NULL, payload TEXT NOT NULL,
        UNIQUE(doc_id, revision)
    )""")
    # Adopt earlier snapshot-only collections without changing their source metadata.
    for url, stored in connection.execute("SELECT url, payload FROM pages").fetchall():
        payload = json.loads(stored)
        payload.setdefault("revision", 1)
        payload.setdefault("operation", "upsert")
        serialized = json.dumps(payload, ensure_ascii=False)
        connection.execute("UPDATE pages SET payload = ? WHERE url = ?", (serialized, url))
        connection.execute(
            "INSERT OR IGNORE INTO changes(doc_id, revision, payload) VALUES (?, ?, ?)",
            (url, payload["revision"], serialized),
        )
    connection.commit()
    owned_client = client is None
    client = client or httpx.Client(
        timeout=float(config["timeout_seconds"]),
        follow_redirects=True,
        headers={"User-Agent": config["user_agent"]},
    )
    robots: dict[str, Protego] = {}
    last_request: dict[str, float] = {}
    events: list[dict] = []
    queue = deque(canonical_url(url) for url in config["seeds"])
    queue.extend(row[0] for row in connection.execute("SELECT url FROM pages ORDER BY url"))
    visited: set[str] = set()
    changes: list[dict] = []
    started = time.perf_counter()

    def get(url: str, **kwargs) -> httpx.Response:
        host = urlsplit(url).netloc
        delay = float(config["delay_seconds"])
        origin = f"{urlsplit(url).scheme}://{host}"
        if origin in robots:
            delay = max(delay, robots[origin].crawl_delay(config["user_agent"]) or 0)
        time.sleep(max(0.0, delay - (time.monotonic() - last_request.get(host, 0))))
        try:
            return client.get(url, **kwargs)
        finally:
            last_request[host] = time.monotonic()

    try:
        while queue and len(visited) < max_pages:
            url = queue.popleft()
            if url in visited or not in_scope(
                url, config["allowed_hosts"], config["allowed_path_prefixes"]
            ):
                continue
            visited.add(url)
            event = {"url": url, "fetched_at": utc_now()}
            try:
                parsed = urlsplit(url)
                origin = f"{parsed.scheme}://{parsed.netloc}"
                if origin not in robots:
                    response = get(origin + "/robots.txt")
                    if response.status_code in {404, 410}:
                        parser = Protego.parse("User-agent: *\nAllow: /")
                    elif response.status_code == 200:
                        parser = Protego.parse(response.text)
                    else:
                        raise ValueError(f"robots.txt unavailable: HTTP {response.status_code}")
                    robots[origin] = parser
                if not robots[origin].can_fetch(url, config["user_agent"]):
                    event["status"] = "robots_denied"
                    events.append(event)
                    continue
                previous = connection.execute(
                    "SELECT etag, modified, content_hash, payload FROM pages WHERE url = ?", (url,)
                ).fetchone()
                previous_payload = json.loads(previous[3]) if previous else None
                headers = {}
                active_previous = previous and previous_payload["operation"] == "upsert"
                if active_previous and previous[0]:
                    headers["If-None-Match"] = previous[0]
                if active_previous and previous[1]:
                    headers["If-Modified-Since"] = previous[1]
                response = get(url, headers=headers)
                event["http_status"] = response.status_code
                event["decoded_body_bytes"] = len(response.content)
                if response.status_code in {404, 410}:
                    outgoing_links = []
                    event["status"] = "source_missing"
                    if active_previous:
                        payload = {
                            **previous_payload,
                            "revision": previous_payload["revision"] + 1,
                            "operation": "delete",
                            "fetched_at": event["fetched_at"],
                        }
                        serialized = json.dumps(payload, ensure_ascii=False)
                        with connection:
                            connection.execute(
                                "UPDATE pages SET etag=NULL, modified=NULL, payload=? WHERE url=?",
                                (serialized, url),
                            )
                            connection.execute(
                                "INSERT INTO changes(doc_id, revision, payload) VALUES (?, ?, ?)",
                                (url, payload["revision"], serialized),
                            )
                        changes.append(payload)
                        event["status"] = "deleted_at_source"
                elif response.status_code == 304:
                    if not active_previous:
                        raise ValueError("304 response without a cached document")
                    event["status"] = "not_modified"
                    outgoing_links = json.loads(previous[3]).get("links", [])
                else:
                    response.raise_for_status()
                    if not in_scope(
                        str(response.url), config["allowed_hosts"], config["allowed_path_prefixes"]
                    ):
                        raise ValueError("Redirect left the configured collection scope")
                    if "html" not in response.headers.get("content-type", ""):
                        raise ValueError("Response is not HTML")
                    tree = html.fromstring(response.content)
                    raw_sha256 = hashlib.sha256(response.content).hexdigest()
                    raw_path = raw_root / f"{raw_sha256}.html"
                    if not raw_path.exists():
                        raw_path.write_bytes(response.content)
                    extraction_started = time.perf_counter()
                    body = trafilatura.extract(
                        response.text, include_comments=False, include_tables=True
                    )
                    event["extraction_seconds"] = time.perf_counter() - extraction_started
                    event["extraction_calls"] = 1
                    if not body or not body.strip():
                        raise ValueError("Main-text extraction returned empty content")
                    titles = tree.xpath("//h1[1]//text()") or tree.xpath("//title/text()")
                    title = " ".join(part.strip() for part in titles if part.strip())
                    digest = hashlib.sha256((title + "\n" + body).encode()).hexdigest()
                    outgoing_links = sorted(
                        {
                            canonical_url(urljoin(str(response.url), link))
                            for link in tree.xpath("//a[@href]/@href")
                            if in_scope(
                                canonical_url(urljoin(str(response.url), link)),
                                config["allowed_hosts"],
                                config["allowed_path_prefixes"],
                            )
                        }
                    )
                    payload = {
                        "doc_id": url,
                        "title": title,
                        "text": body,
                        "source": name,
                        "source_url": url,
                        "fetched_at": event["fetched_at"],
                        "source_version": config.get("source_version"),
                        "license": "Check source repository/site before redistribution",
                        "raw_file": str(raw_path.resolve()),
                        "raw_sha256": raw_sha256,
                        "links": outgoing_links,
                    }
                    changed = not active_previous or previous[2] != digest
                    if changed:
                        payload["revision"] = previous_payload["revision"] + 1 if previous else 1
                        payload["operation"] = "upsert"
                    else:
                        # A new check time or ETag must not mutate an existing revision.
                        payload = {**previous_payload, "links": outgoing_links}
                    serialized = json.dumps(payload, ensure_ascii=False)
                    with connection:
                        connection.execute(
                            "INSERT INTO pages VALUES (?, ?, ?, ?, ?) ON CONFLICT(url) DO UPDATE SET "
                            "etag=excluded.etag, modified=excluded.modified, content_hash=excluded.content_hash, payload=excluded.payload",
                            (
                                url,
                                response.headers.get("etag"),
                                response.headers.get("last-modified"),
                                digest,
                                serialized,
                            ),
                        )
                        if changed:
                            connection.execute(
                                "INSERT INTO changes(doc_id, revision, payload) VALUES (?, ?, ?)",
                                (url, payload["revision"], serialized),
                            )
                    if changed:
                        changes.append(payload)
                    event["status"] = "updated" if changed else "unchanged_content"
                    event["characters"] = len(body)
                for candidate in outgoing_links:
                    if candidate not in visited:
                        queue.append(candidate)
            except (httpx.HTTPError, ValueError) as exc:
                event["status"] = "failed"
                event["error"] = str(exc)
            events.append(event)
        count = write_jsonl(
            collection / "corpus.jsonl",
            (
                json.loads(row[0])
                for row in connection.execute("SELECT payload FROM pages ORDER BY url")
                if json.loads(row[0])["operation"] == "upsert"
            ),
        )
        write_jsonl(
            collection / "history.jsonl",
            (json.loads(row[0]) for row in connection.execute("SELECT payload FROM changes ORDER BY sequence")),
        )
    finally:
        connection.close()
        if owned_client:
            client.close()
    stamp = utc_now().replace(":", "-")
    write_jsonl(collection / "events" / f"{stamp}.jsonl", events)
    change_path = collection / "updates" / f"{stamp}.jsonl"
    write_jsonl(change_path, changes)
    report = {
        "collection": name,
        "created_at": utc_now(),
        "attempted_pages": len(visited),
        "stored_documents": count,
        "change_events": len(changes),
        "change_events_file": str(change_path.resolve()),
        "history_file": str((collection / "history.jsonl").resolve()),
        "elapsed_seconds": time.perf_counter() - started,
        "cost": {
            "decoded_html_body_bytes": sum(event.get("decoded_body_bytes", 0) for event in events),
            "main_text_extraction_calls": sum(event.get("extraction_calls", 0) for event in events),
            "main_text_extraction_seconds": sum(
                event.get("extraction_seconds", 0) for event in events
            ),
            "scope": "Page response bodies after HTTP decoding; excludes robots.txt, headers and transport compression. Not a wire-bandwidth measurement.",
        },
        "status_counts": {
            status: sum(event["status"] == status for event in events)
            for status in sorted({event["status"] for event in events})
        },
        "corpus": str((collection / "corpus.jsonl").resolve()),
        "raw_snapshot_directory": str(raw_root.resolve()),
        "scope": "Budgeted HTML collection with robots checks, HTTP validators and extraction. No relevance labels are generated.",
        "not_implemented": [
            "scheduler (cached pages join the bounded refresh queue)",
            "dynamic browser rendering",
        ],
    }
    write_json(collection / "latest_crawl.json", report)
    return report
