"""Allocate a short ranker's input to query-relevant windows, without gold labels."""
from __future__ import annotations

import math
from collections import Counter

from searchdata.retrieval import tokenize


def choose_window(query: str, text: str, tokenizer, max_length: int = 512,
                  query_budget: int = 128, select_relevant: bool = True) -> tuple[tuple[str, str], dict]:
    if not 8 <= query_budget < max_length - 16:
        raise ValueError("Invalid query/context token budget")
    query_tokens = tokenizer.encode(query, add_special_tokens=False, verbose=False)
    if len(query_tokens) > query_budget:
        half = query_budget // 2
        selected_query = query_tokens[:half] + query_tokens[-(query_budget - half):]
    else:
        selected_query = query_tokens
    query_text = tokenizer.decode(selected_query, skip_special_tokens=True)
    budget = max_length - len(selected_query) - tokenizer.num_special_tokens_to_add(pair=True)
    doc_tokens = tokenizer.encode(text, add_special_tokens=False, verbose=False)
    # Half-window overlap reduces cuts through a technical explanation or code example.
    windows = [tokenizer.decode(doc_tokens[start:start + budget], skip_special_tokens=True)
               for start in range(0, max(1, len(doc_tokens)), max(1, budget // 2))]
    frequencies = [Counter(tokenize(window)) for window in windows]
    terms = set(tokenize(query))
    lengths = [sum(counts.values()) for counts in frequencies]
    average = sum(lengths) / max(1, len(lengths))
    df = {term: sum(term in counts for counts in frequencies) for term in terms}
    scores = []
    for counts, length in zip(frequencies, lengths, strict=True):
        score = 0.0
        for term in terms:
            freq = counts.get(term, 0)
            if freq:
                idf = math.log(1 + (len(windows) - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * freq * 2.5 / (freq + 1.5 * (0.25 + 0.75 * length / max(1, average)))
        scores.append(score)
    selected = max(range(len(windows)), key=lambda i: (scores[i], -i)) if select_relevant else 0
    return (query_text, windows[selected]), {"available_windows": len(windows),
                                            "selected_window": selected,
                                            "query_was_shortened": len(query_tokens) > len(selected_query),
                                            "non_prefix_window": selected > 0}
