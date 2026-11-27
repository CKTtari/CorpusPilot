from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query

from searchdata.datasets import load_documents
from searchdata.model_validation import validate_cross_encoder_checkpoint
from searchdata.rank_fusion import rrf
from searchdata.retrieval import BM25Index
from searchdata.storage import read_jsonl


def create_app(corpus: Path, reranker_path: Path | None = None,
               tokenizer_mode: str = "plain") -> FastAPI:
    index = BM25Index(load_documents(corpus), tokenizer_mode=tokenizer_mode)
    documents = {row["doc_id"]: row for row in index.documents}
    metadata = {row.get("doc_id", row.get("_id")): row for row in read_jsonl(corpus)} if corpus.suffix == ".jsonl" else {}
    reranker = None
    if reranker_path is not None:
        validate_cross_encoder_checkpoint(reranker_path)
        import torch
        from sentence_transformers import CrossEncoder

        torch.set_num_threads(4)
        reranker = CrossEncoder(str(reranker_path.resolve()), max_length=384, device="cpu",
                               local_files_only=True)
    app = FastAPI(title="SearchData technical retrieval", version="0.2.0")

    @app.get("/health")
    def health():
        return {"status": "ok", "documents": len(documents),
                "engine": "bm25-cross-encoder" if reranker is not None else "bm25-local",
                "tokenizer_mode": tokenizer_mode, "default_rerank": False,
                "known_versions": sorted({r["source_version"] for r in metadata.values() if r.get("source_version")})}

    def describe(hit: dict, full_text: bool = False):
        did = hit["doc_id"]
        meta, doc = metadata.get(did, {}), documents[did]
        return {**hit, "title": doc["title"],
                "text" if full_text else "snippet": doc["text"] if full_text else doc["text"][:600],
                "source_url": meta.get("source_url"), "heading_path": meta.get("heading_path", []),
                "source_version": meta.get("source_version"),
                "code_blocks": meta.get("code_blocks"), "parent_doc_id": meta.get("parent_doc_id")}

    @app.get("/document")
    def document(doc_id: str):
        if doc_id not in documents:
            raise HTTPException(404, "Document not found")
        return describe({"doc_id": doc_id}, full_text=True)

    @app.get("/search")
    def search(
        q: Annotated[str, Query(min_length=1)],
        limit: Annotated[int, Query(ge=1, le=100)] = 10,
        rerank: bool = False,
        fuse: bool = True,
        source_version: Annotated[str | None, Query(min_length=1)] = None,
        include_unknown_version: bool = False,
    ):
        if include_unknown_version and source_version is None:
            raise HTTPException(422, 'include_unknown_version requires source_version')
        eligible_ids = None
        if source_version is not None:
            eligible_ids = {did for did in documents
                            if metadata.get(did, {}).get('source_version') == source_version
                            or (include_unknown_version and not metadata.get(did, {}).get('source_version'))}
        hits = index.search(q, max(limit, 20) if reranker is not None and rerank else limit,
                            eligible_ids, require_match=True)
        method = "bm25-local"
        if reranker is not None and rerank and hits:
            lexical_order = [hit["doc_id"] for hit in hits]
            scores = reranker.predict([(q, documents[h["doc_id"]]["title"] + "\n" + documents[h["doc_id"]]["text"]) for h in hits],
                                      batch_size=4, show_progress_bar=False)
            hits = [{**hit, "bm25_score": hit["score"], "score": float(score)}
                    for hit, score in zip(hits, scores, strict=True)]
            hits.sort(key=lambda h: (-h["score"], h["doc_id"]))
            method = "bm25-cross-encoder"
            if fuse:
                neural_order = [hit["doc_id"] for hit in hits]
                ordering = rrf(lexical_order, neural_order)
                by_id = {hit["doc_id"]: hit for hit in hits}
                hits = [{**by_id[did], "reranker_score": by_id[did]["score"],
                         "score": 1 / (60 + lexical_order.index(did) + 1) + 1 / (60 + neural_order.index(did) + 1)}
                        for did in ordering]
                method = "bm25-cross-encoder-rrf"
        return {
            "query": q,
            "method": method,
            "source_version_filter": source_version,
            "include_unknown_version": include_unknown_version,
            "hits": [describe(hit) for hit in hits[:limit]],
            "version_note": "Unknown versions remain unknown; relevance does not certify compatibility.",
        }

    return app
