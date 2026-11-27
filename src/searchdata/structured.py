"""Extract document structure without flattening executable examples."""
from __future__ import annotations

import hashlib
import re
from copy import deepcopy

from lxml import html

PARSER_VERSION = "html-blocks-v4"
BLOCK_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre", "table", "dt"}


def definition_text(element) -> str:
    """Separate Sphinx parameter names from adjacent type classifiers."""
    copy = deepcopy(element)
    for classifier in copy.xpath('.//*[contains(concat(" ", normalize-space(@class), " "), " classifier ")]'):
        classifier.text = ' ' + (classifier.text or '')
    return ' '.join(copy.text_content().split())


def extract_document(page: str, url: str, declared_version: str | None = None) -> dict:
    tree = html.fromstring(page)
    candidates = tree.xpath('//*[@id="content-area"] | //main | //article')
    content = deepcopy(candidates[0] if candidates else tree)
    for element in list(content.xpath('.//script|.//style|.//nav|.//aside|.//button|.//noscript')):
        if element.getparent() is not None:
            element.drop_tree()
    title = tree.xpath("string((//h1)[1])").strip() or tree.xpath("string(//title)").strip()
    blocks, headings = [], []
    for element in content.iter():
        if element.tag not in BLOCK_TAGS:
            continue
        if any(parent.tag in {"pre", "table", "li", "dt"} for parent in element.iterancestors()
               if parent is not content):
            continue
        tag = element.tag
        if tag == "pre":
            text = element.text_content().rstrip("\n")
            kind = "code"
        elif tag == "table":
            text = "\n".join(" | ".join(" ".join(cell.text_content().split()) for cell in row.xpath("./th|./td"))
                             for row in element.xpath(".//tr"))
            kind = "table"
        else:
            text = definition_text(element) if tag == 'dt' else " ".join(element.text_content().split())
            kind = "heading" if tag.startswith("h") else "signature" if tag == "dt" else "text"
        if not text.strip():
            continue
        if kind == "heading":
            level = int(tag[1])
            headings = [(old_level, value) for old_level, value in headings if old_level < level]
            headings.append((level, text))
        classes = " ".join(element.xpath(".//@class") + [element.get("class", "")])
        language = re.search(r"(?:language-|lang-)([\w+-]+)", classes)
        path = [value for _, value in headings]
        signature = None
        if tag == "dt":
            signature = text
        else:
            # A Sphinx definition's signature often lives in a sibling <dt>,
            # outside the <dd> containing its description and examples.
            definitions = element.xpath("ancestor::dd[1]/preceding-sibling::dt[1]")
            if definitions:
                signature = definition_text(definitions[0]) or None
        if signature:
            path.append(signature)
        blocks.append({"block_id": f"b{len(blocks)}", "kind": kind, "text": text,
                       "heading_path": path,
                       "signature": signature,
                       "anchor": element.get("id"),
                       "language": language.group(1) if language else None})
    text = "\n\n".join(block["text"] for block in blocks)
    if not text.strip():
        raise ValueError("Structured extraction returned empty content")
    return {"doc_id": url, "source_url": url, "title": title, "text": text,
            "blocks": blocks, "parser_version": PARSER_VERSION,
            "source_version": declared_version, "version_origin": "collection_config" if declared_version else "unknown",
            "code_blocks": sum(b["kind"] == "code" for b in blocks),
            "table_blocks": sum(b["kind"] == "table" for b in blocks)}


def chunk_document(document: dict, target_chars: int = 1800) -> list[dict]:
    if target_chars < 100:
        raise ValueError("Chunk target must be at least 100 characters")
    chunks, pending, pending_chars = [], [], 0

    def emit():
        nonlocal pending, pending_chars
        if not pending:
            return
        path = pending[0]["heading_path"]
        text = "\n\n".join(block["text"] for block in pending)
        if pending[0].get("signature") and pending[0]["kind"] != "signature":
            text = pending[0]["signature"] + "\n\n" + text
        version = document.get("parser_version", PARSER_VERSION)
        identity = document["doc_id"] + "\0" + version + "\0" + ",".join(b["block_id"] for b in pending) + "\0" + text
        chunks.append({"doc_id": document["doc_id"] + "#" + hashlib.sha256(identity.encode()).hexdigest()[:20],
                       "parent_doc_id": document["doc_id"], "title": document["title"],
                       "text": text, "source_url": document["source_url"], "heading_path": path,
                       "source_version": document.get("source_version"), "parser_version": version,
                       "block_ids": [b["block_id"] for b in pending],
                       "block_kinds": [b["kind"] for b in pending],
                       "code_blocks": sum(b["kind"] == "code" for b in pending),
                       "oversized_atomic_block": len(text) > target_chars})
        pending, pending_chars = [], 0

    for block in document["blocks"]:
        if pending and (pending_chars + len(block["text"]) > target_chars or
                        block["heading_path"] != pending[0]["heading_path"]):
            emit()
        pending.append(block)
        pending_chars += len(block["text"]) + 2
        if block["kind"] in {"code", "table"} or pending_chars >= target_chars:
            emit()
    emit()
    return chunks
