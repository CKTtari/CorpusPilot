"""Compare captured HTML extraction with separately fetched authored Markdown code."""
from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path

import httpx
import trafilatura
from lxml import etree
from protego import Protego

from searchdata.storage import read_jsonl, utc_now, write_json, write_jsonl


def fenced_records(markdown: str) -> list[dict]:
    # Fences inside MDX CodeGroup/Tab wrappers remain standard fenced code.
    blocks, current, fence, language = [], [], None, "unknown"
    for line in markdown.splitlines():
        match = re.match(r"^\s*(`{3,}|~{3,})(.*)$", line)
        if fence is None and match:
            fence = match.group(1)
            language = match.group(2).strip().split()[0] if match.group(2).strip() else "unknown"
            current = []
        elif fence is not None and re.match(r"^\s*" + re.escape(fence[0]) + "{" + str(len(fence)) + r",}\s*$", line):
            text = "\n".join(current).strip("\n")
            if text.strip():
                blocks.append({"text": text, "language": language})
            current, fence = [], None
        elif fence is not None:
            current.append(line)
    return blocks


def fenced_code(markdown: str) -> list[str]:
    return [record["text"] for record in fenced_records(markdown)]


def normalize_code(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").strip("\n").splitlines())


def audit_extraction(collection: Path, output: Path, limit: int = 20, offline: bool = False) -> dict:
    if limit < 1:
        raise ValueError("Page limit must be positive")
    documents = sorted(read_jsonl(collection / "corpus.jsonl"), key=lambda d: d["doc_id"])[:limit]
    baseline = {r["doc_id"]: r for r in read_jsonl(collection / "baseline.jsonl")}
    references = output / "references"
    references.mkdir(parents=True, exist_ok=True)
    rows, robots = [], {}
    totals = {"blocks": 0, "baseline_preserved": 0, "structured_preserved": 0,
              "baseline_whitespace_insensitive": 0, "structured_whitespace_insensitive": 0,
              "configured_xml_preserved": 0}
    language_counts: dict[str, dict] = {}
    with httpx.Client(timeout=35, follow_redirects=True, headers={"User-Agent": "SearchDataResearch/0.2"}) as client:
        for doc in documents:
            from urllib.parse import urlsplit
            parsed = urlsplit(doc["source_url"])
            origin = f"{parsed.scheme}://{parsed.netloc}"
            url = doc["source_url"] + ".md"
            reference = references / (hashlib.sha256(url.encode()).hexdigest() + ".md")
            if offline and not reference.exists():
                rows.append({"url": url, "status": "no_cached_reference"})
                continue
            if not offline and origin not in robots:
                response = client.get(origin + "/robots.txt")
                if response.status_code in {404, 410}:
                    robots[origin] = Protego.parse("User-agent: *\nAllow: /")
                else:
                    response.raise_for_status()
                    robots[origin] = Protego.parse(response.text)
            if not offline and not robots[origin].can_fetch(url, "SearchDataResearch/0.2"):
                rows.append({"url": url, "status": "robots_denied"})
                continue
            if not offline:
                time.sleep(max(1, robots[origin].crawl_delay("SearchDataResearch/0.2") or 0))
                response = client.get(url)
                if response.status_code != 200 or "markdown" not in response.headers.get("content-type", ""):
                    rows.append({"url": url, "status": "no_markdown", "http_status": response.status_code})
                    continue
                from searchdata.storage import preserve_existing
                preserve_existing(reference)
                reference.write_text(response.text, encoding="utf-8")
            source_records = fenced_records(reference.read_text(encoding="utf-8"))
            blocks = [normalize_code(record["text"]) for record in source_records]
            plain = normalize_code(baseline[doc["doc_id"]]["text"])
            structured = normalize_code(doc["text"])
            xml = trafilatura.extract(Path(doc["raw_file"]).read_bytes(), include_comments=False,
                                      include_tables=True, include_formatting=True, output_format="xml")
            decoded_xml = normalize_code("".join(etree.fromstring(xml.encode()).itertext())) if xml else ""
            xml_preserved = sum(code in decoded_xml for code in blocks)
            totals["configured_xml_preserved"] += xml_preserved
            for record, code in zip(source_records, blocks, strict=True):
                by_language = language_counts.setdefault(record["language"], {"reference": 0, "baseline": 0, "structured": 0})
                by_language["reference"] += 1
                by_language["baseline"] += code in plain
                by_language["structured"] += code in structured
            a = sum(code in plain for code in blocks)
            b = sum(code in structured for code in blocks)
            totals["blocks"] += len(blocks)
            totals["baseline_preserved"] += a
            totals["structured_preserved"] += b
            compact_plain, compact_structured = "".join(plain.split()), "".join(structured.split())
            lexical_a = sum("".join(code.split()) in compact_plain for code in blocks)
            lexical_b = sum("".join(code.split()) in compact_structured for code in blocks)
            totals["baseline_whitespace_insensitive"] += lexical_a
            totals["structured_whitespace_insensitive"] += lexical_b
            rows.append({"url": url, "status": "audited", "reference_code_blocks": len(blocks),
                         "baseline_exact_preserved": a, "structured_exact_preserved": b,
                         "missing_from_both": sum(code not in plain and code not in structured for code in blocks),
                         "baseline_whitespace_insensitive": lexical_a,
                         "structured_whitespace_insensitive": lexical_b,
                         "configured_xml_preserved": xml_preserved,
                         "unique_reference_blocks": len(set(blocks)),
                         "unique_baseline_preserved": sum(code in plain for code in set(blocks)),
                         "unique_structured_preserved": sum(code in structured for code in set(blocks)),
                         "reference_file": str(reference.resolve())})
    summary = {"created_at": utc_now(), "attempted_pages": len(documents),
               "audited_pages": sum(r["status"] == "audited" for r in rows), **totals,
               "baseline_code_preservation": totals["baseline_preserved"] / totals["blocks"] if totals["blocks"] else None,
               "structured_code_preservation": totals["structured_preserved"] / totals["blocks"] if totals["blocks"] else None,
               "baseline_lexical_preservation": totals["baseline_whitespace_insensitive"] / totals["blocks"] if totals["blocks"] else None,
               "structured_lexical_preservation": totals["structured_whitespace_insensitive"] / totals["blocks"] if totals["blocks"] else None,
               "configured_xml_preservation": totals["configured_xml_preserved"] / totals["blocks"] if totals["blocks"] else None,
               "configured_baseline": "trafilatura include_formatting=True, output_format=xml, decoded to text after XML entity/tag handling; comments off, tables on",
               "by_fence_language": language_counts,
               "metric": "Authored Markdown fenced snippets found verbatim after line-ending/trailing-space normalization. Internal indentation preserved.",
               "limitations": ["Automatic structural reference, not human semantic quality or answer accuracy",
                               "Same-site Markdown fetched later than HTML; content drift and alternate tab variants may disagree",
                               "First pages by source URL, not a representative random sample"]}
    audited = [r for r in rows if r["status"] == "audited" and r["reference_code_blocks"] > 0]
    if audited:
        import numpy as np

        rng = np.random.default_rng(42)
        differences, xml_differences = [], []
        for _ in range(2000):
            selected = [audited[i] for i in rng.integers(0, len(audited), size=len(audited))]
            count = sum(r["reference_code_blocks"] for r in selected)
            differences.append(sum(r["structured_exact_preserved"] - r["baseline_exact_preserved"] for r in selected) / count)
            xml_differences.append(sum(r["structured_exact_preserved"] - r["configured_xml_preserved"] for r in selected) / count)
        summary["page_cluster_bootstrap_delta_ci95"] = np.quantile(differences, [0.025, 0.975]).tolist()
        summary["vs_configured_xml_delta_ci95"] = np.quantile(xml_differences, [0.025, 0.975]).tolist()
        summary["unique_per_page_reference_blocks"] = sum(r["unique_reference_blocks"] for r in audited)
        summary["unique_per_page_baseline_preserved"] = sum(r["unique_baseline_preserved"] for r in audited)
        summary["unique_per_page_structured_preserved"] = sum(r["unique_structured_preserved"] for r in audited)
    write_jsonl(output / "per_page.jsonl", rows)
    write_json(output / "summary.json", summary)
    return summary
