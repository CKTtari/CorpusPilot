import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from searchdata.extraction_audit import fenced_code
from searchdata.freshstack import convert_freshstack, nugget_metrics
from searchdata.storage import read_jsonl
from searchdata.structured import chunk_document, extract_document


def test_sphinx_signature_follows_description_when_chunk_is_split():
    page = ('<html><main><h1>Math</h1><dl class="py function">'
            '<dt id="math.cbrt">math.cbrt(x)</dt><dd><p>' + 'Cube root. ' * 18 + '</p>'
            '<pre>print(math.cbrt(8))\n</pre></dd></dl></main></html>')
    document = extract_document(page, 'https://example.org/math')
    chunks = chunk_document(document, 100)
    descriptions = [c for c in chunks if 'Cube root.' in c['text']]
    examples = [c for c in chunks if 'print(math.cbrt(8))' in c['text']]
    assert len(descriptions) == 1 and 'math.cbrt(x)' in descriptions[0]['text']
    assert len(examples) == 1 and 'math.cbrt(x)' in examples[0]['text']
    assert all(c['parser_version'] == 'html-blocks-v4' for c in chunks)


def test_markdownify_adapter_keeps_signature_and_parser_lineage():
    pytest.importorskip('markdownify')
    pytest.importorskip('markdown_it')
    from searchdata.markdown_extraction import extract_markdown_document

    page = ('<html><div role="main"><h1>Math</h1><dl>'
            '<dt id="math.cbrt">math.cbrt(x)</dt>'
            '<dd><p>Cube root of x.</p><pre>def demo():\n    return 8</pre></dd>'
            '</dl></div></html>')
    document = extract_markdown_document(page, 'https://example.org/math', '3.13')
    chunks = chunk_document(document, 100)
    assert any('Cube root' in c['text'] and 'cbrt' in ' '.join(c['heading_path']) for c in chunks)
    assert any('return 8' in c['text'] for c in chunks)
    assert all(c['parser_version'] == 'markdownify-markdown-it-v1' for c in chunks)


def test_structured_code_keeps_indentation_and_avoids_nested_duplicates():
    page = '''<html><h1>Guide</h1><main><nav>Ignore navigation</nav>
    <h2 id="config">Configuration</h2><p>Set <code>batch_size</code> before running.</p>
    <pre><code class="language-python">def run():
    return 42
</code><button>Copy</button></pre>
    <table><tr><th>Version</th><th>Flag</th></tr><tr><td>2</td><td>enabled</td></tr></table>
    <ul><li>Outer<ul><li>Inner</li></ul></li></ul><script>Ignore script</script></main></html>'''
    document = extract_document(page, "https://example.org/guide")
    code = [b for b in document["blocks"] if b["kind"] == "code"]
    assert len(code) == 1
    assert code[0]["text"] == "def run():\n    return 42"
    assert code[0]["language"] == "python"
    assert "Copy" not in document["text"]
    assert "Ignore" not in document["text"]
    assert document["table_blocks"] == 1
    assert document["source_version"] is None
    chunks = chunk_document(document, 100)
    assert any("def run():\n    return 42" in c["text"] for c in chunks)
    assert all(c["source_version"] is None for c in chunks)


def test_nugget_coverage_keeps_unretrievable_and_missing_query_denominators():
    nuggets = [
        {"query_id": "q", "nugget_id": "q_1", "relevant_ids": ["a", "b"]},
        {"query_id": "q", "nugget_id": "q_2", "relevant_ids": []},
        {"query_id": "missing", "nugget_id": "missing_1", "relevant_ids": ["c"]},
    ]
    metrics, rows = nugget_metrics(nuggets, {"q": ["a", "b"]}, (10,))
    assert metrics["nugget_coverage@10"] == 0.25
    assert metrics["support_hit@10"] == 0.5
    assert metrics["complete_coverage@10"] == 0
    assert len(rows) == 2
    with pytest.raises(ValueError, match="Duplicate"):
        nugget_metrics(nuggets, {"q": ["a", "a"]})


def test_adapter_preserves_nugget_grades_and_upstream_duplicate_policy(tmp_path):
    corpus = tmp_path / "corpus.parquet"
    queries = tmp_path / "queries.parquet"
    pq.write_table(pa.Table.from_pylist([
        {"_id": "d", "title": "old", "text": "old"},
        {"_id": "d", "title": "new", "text": "new"},
        {"_id": "n", "title": "negative", "text": "negative"},
    ]), corpus)
    pq.write_table(pa.Table.from_pylist([{"query_id": "q", "query_title": "Question",
        "query_text": "Details", "nuggets": [
            {"_id": "q_1", "text": "First", "relevant_corpus_ids": ["d"], "non_relevant_corpus_ids": ["n"]},
            {"_id": "q_2", "text": "Second", "relevant_corpus_ids": ["d"], "non_relevant_corpus_ids": []},
        ]}]), queries)
    out = tmp_path / "converted"
    result = convert_freshstack(corpus, queries, out)
    assert result["documents"] == 2
    assert result["conflicting_duplicate_rows"] == 1
    assert next(read_jsonl(out / "corpus.jsonl"))["text"] == "new"
    assert "q\td\t2" in (out / "qrels/test.tsv").read_text()
    assert not (out / "qrels/train.tsv").exists()


def test_markdown_fences_preserve_indentation_and_nested_backticks():
    markdown = '````python\ndef f():\n    return "```"\n````\n~~~text\nsecond\n~~~'
    assert fenced_code(markdown) == ['def f():\n    return "```"', 'second']


def test_inverted_bm25_matches_reference_for_repetition_oov_and_negative_idf():
    import numpy as np

    from searchdata.retrieval import BM25Index, tokenize
    docs = [{"doc_id": str(i), "title": "shared", "text": "shared " + "word " * i + str(i % 4)} for i in range(1, 30)]
    index = BM25Index(docs)
    for query in ['shared', 'word word 2', 'missing', '1 3 shared word', '']:
        expected = index.model.get_scores(tokenize(query))
        actual = index.score_tokens(tokenize(query))
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_context_window_finds_late_evidence_and_keeps_fixed_input_budget():
    from searchdata.context_selection import choose_window

    class WordTokenizer:
        def encode(self, text, **kwargs):
            return text.split()

        def decode(self, tokens, **kwargs):
            return " ".join(tokens)

        def num_special_tokens_to_add(self, pair):
            return 3

    tokenizer = WordTokenizer()
    query = "Which critical_api requires required_setting ?"
    text = "unrelated introduction " * 80 + "critical_api required_setting " * 6
    selected, stats = choose_window(query, text, tokenizer, max_length=32, query_budget=8)
    prefix, _ = choose_window(query, text, tokenizer, max_length=32, query_budget=8, select_relevant=False)
    assert "critical_api" in selected[1]
    assert "critical_api" not in prefix[1]
    assert stats['selected_window'] > 0
    assert len(selected[0].split()) + len(selected[1].split()) + 3 <= 32


def test_code_analyzer_retains_exact_identifiers_and_exposes_word_parts():
    from searchdata.retrieval import tokenize_code

    tokens = tokenize_code('SQLContext batch_size HTTPResponse200')
    assert {'sqlcontext', 'sql', 'context', 'batch_size', 'batch', 'size', 'httpresponse200', 'http', 'response', '200'} <= set(tokens)
