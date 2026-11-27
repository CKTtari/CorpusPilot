"""Collect post-benchmark community questions with answer provenance, not invented qrels."""
from __future__ import annotations

import html as html_text
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from lxml import html

from searchdata.storage import utc_now, write_json, write_jsonl


def collect_community_questions(root: Path, pagesize: int = 50) -> dict:
    if not 1 <= pagesize <= 100:
        raise ValueError("Stack Exchange pagesize must be 1..100")
    output = root / "questions" / "stackoverflow-langchain-2025plus"
    fetched = utc_now()
    parameters = {"site": "stackoverflow", "tagged": "langchain", "accepted": "True",
                  "pagesize": pagesize, "order": "desc", "sort": "creation",
                  "filter": "withbody", "fromdate": 1735689600}
    with httpx.Client(timeout=45, headers={"User-Agent": "SearchDataResearch/0.2"}) as client:
        response = client.get("https://api.stackexchange.com/2.3/search/advanced", params=parameters)
        response.raise_for_status()
        payload = response.json()
        if payload.get("backoff"):
            time.sleep(payload["backoff"])
        questions = payload.get("items", [])
        ids = [str(q["accepted_answer_id"]) for q in questions]
        if not ids:
            raise ValueError("No accepted-answer questions returned")
        answers_response = client.get("https://api.stackexchange.com/2.3/answers/" + ";".join(ids),
                                      params={"site": "stackoverflow", "filter": "withbody", "pagesize": 100})
        answers_response.raise_for_status()
        answer_payload = answers_response.json()
    write_json(output / "raw/questions.json", payload)
    write_json(output / "raw/answers.json", answer_payload)
    answers = {a["answer_id"]: a for a in answer_payload.get("items", [])}
    rows, targets = [], set()
    for question in questions:
        answer = answers.get(question["accepted_answer_id"])
        if answer is None:
            continue
        qtree = html.fromstring(question["body"])
        atree = html.fromstring(answer["body"])
        links = sorted(set(atree.xpath("//a[@href]/@href")))
        document_links = [link for link in links if urlsplit(link).hostname in
                          {"docs.langchain.com", "python.langchain.com", "api.python.langchain.com"}]
        targets.update(document_links)
        rows.append({"query_id": "so-" + str(question["question_id"]),
                     "title": html_text.unescape(question["title"]),
                     "question_text": qtree.text_content(), "question_html": question["body"],
                     "source_url": question["link"], "created_at_unix": question["creation_date"],
                     "fetched_at": fetched, "tags": question["tags"],
                     "question_author": question.get("owner", {}).get("display_name"),
                     "question_author_url": question.get("owner", {}).get("link"),
                     "question_license": question.get("content_license"),
                     "accepted_answer_id": str(answer["answer_id"]),
                     "accepted_answer_url": "https://stackoverflow.com/a/" + str(answer["answer_id"]),
                     "answer_text": atree.text_content(), "answer_html": answer["body"],
                     "answer_author": answer.get("owner", {}).get("display_name"),
                     "answer_author_url": answer.get("owner", {}).get("link"),
                     "answer_license": answer.get("content_license"), "answer_score": answer["score"],
                     "question_code_blocks": len(qtree.xpath("//pre")),
                     "answer_code_blocks": len(atree.xpath("//pre")),
                     "document_links": document_links, "all_answer_links": links,
                     "label_policy": "Community-accepted answer; not verified documentation support, executable correctness or a negative label."})
    write_jsonl(output / "questions.jsonl", rows)
    write_jsonl(output / "document_targets.jsonl", ({"url": url, "discovered_from": "accepted_answer"} for url in sorted(targets)))
    summary = {"created_at": fetched, "questions": len(rows), "accepted_answers": len(rows),
               "with_question_code": sum(r["question_code_blocks"] > 0 for r in rows),
               "with_answer_code": sum(r["answer_code_blocks"] > 0 for r in rows),
               "with_explicit_doc_reference": sum(bool(r["document_links"]) for r in rows),
               "unique_doc_targets": len(targets), "requests_this_collection": 2,
               "api_quota_remaining": answer_payload.get("quota_remaining"),
               "scope": "Real community questions created from 2025 onward, collected separately from the Oct-2024 benchmark. No automatic train/test split or negative labels.",
               "next_use": "Review question families and source versions; crawl referenced documentation before generating support labels."}
    write_json(output / "source.json", summary)
    return summary
