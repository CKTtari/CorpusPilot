from __future__ import annotations

import re
import time
from array import array

import numpy as np
from rank_bm25 import BM25Okapi

TOKEN = re.compile(r"\w+", re.UNICODE)
IDENTIFIER_PARTS = re.compile(r"[A-Z]+(?=[A-Z][a-z]|[0-9]|$)|[A-Z]?[a-z]+|[0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.casefold())


def tokenize_code(text: str) -> list[str]:
    tokens = []
    for word in TOKEN.findall(text):
        tokens.append(word.casefold())
        parts = IDENTIFIER_PARTS.findall(word)
        if len(parts) > 1:
            tokens.extend(part.casefold() for part in parts if len(part) > 1 and part.casefold() != word.casefold())
    return tokens


class BM25Index:
    def __init__(
        self, documents: list[dict], title_weight: int = 2, k1: float = 1.5, b: float = 0.75,
        tokenizer_mode: str = "plain",
    ):
        start = time.perf_counter()
        if title_weight < 0:
            raise ValueError("title_weight must be nonnegative")
        if tokenizer_mode not in {"plain", "code"}:
            raise ValueError("Unknown tokenizer mode")
        self.tokenizer = tokenize_code if tokenizer_mode == "code" else tokenize
        self.documents = sorted(documents, key=lambda row: row["doc_id"])
        self.ids = np.array([row["doc_id"] for row in self.documents])
        tokenized = [
            self.tokenizer((row["title"] + " ") * title_weight + row["text"]) for row in self.documents
        ]
        if not tokenized or not any(tokenized):
            raise ValueError("No searchable content")
        self.model = BM25Okapi(tokenized, k1=k1, b=b)
        # An inverted posting list implements the same BM25 formula without scanning
        # every document for every token in long technical questions.
        posting_arrays: dict[str, tuple[array, array]] = {}
        for position, frequencies in enumerate(self.model.doc_freqs):
            for token, frequency in frequencies.items():
                if token not in posting_arrays:
                    posting_arrays[token] = (array("I"), array("I"))
                posting_arrays[token][0].append(position)
                posting_arrays[token][1].append(frequency)
        self.postings = {token: (np.asarray(positions, dtype=np.uint32), np.asarray(frequencies, dtype=np.float64))
                         for token, (positions, frequencies) in posting_arrays.items()}
        self.length_normalizer = k1 * (1 - b + b * np.asarray(self.model.doc_len) / self.model.avgdl)
        self.build_seconds = time.perf_counter() - start
        self.parameters = {"title_weight": title_weight, "k1": k1, "b": b, "tokenizer_mode": tokenizer_mode}

    def search(self, query: str, limit: int = 100, eligible_ids: set[str] | None = None,
               require_match: bool = False) -> list[dict]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        tokens = self.tokenizer(query)
        if not tokens or not any(token in self.model.idf for token in tokens):
            return []
        scores = self.score_tokens(tokens)
        matched = None
        if require_match:
            # BM25 scores can be zero even for actual matches (e.g. IDF == 0), so
            # use postings rather than a score threshold to identify candidates.
            matched = np.zeros(len(self.documents), dtype=bool)
            for token in set(tokens):
                posting = self.postings.get(token)
                if posting is not None:
                    matched[posting[0]] = True
        # Stable tie-breaking: results must not depend on parquet partition order.
        positions = np.lexsort((self.ids, -scores))
        if eligible_ids is not None or matched is not None:
            positions = [position for position in positions
                         if (eligible_ids is None or str(self.ids[position]) in eligible_ids)
                         and (matched is None or matched[position])]
        positions = positions[:limit]
        return [
            {"doc_id": str(self.ids[position]), "score": float(scores[position])}
            for position in positions
        ]

    def score_tokens(self, tokens: list[str]) -> np.ndarray:
        scores = np.zeros(len(self.documents), dtype=np.float64)
        for token in tokens:
            posting = self.postings.get(token)
            if posting is None:
                continue
            positions, frequencies = posting
            scores[positions] += self.model.idf[token] * (frequencies * (self.model.k1 + 1) /
                                                         (frequencies + self.length_normalizer[positions]))
        return scores
