import hashlib
import json
import subprocess
import sys
from pathlib import Path

from searchdata.structured import chunk_document, extract_document


def test_document_to_verified_sft_cli(tmp_path):
    raw = b'''<html><h1>Examples</h1><dl><dt id="sort">sort</dt><dd>
      <pre>&gt;&gt;&gt; vals = [1, 2]</pre>
      <pre>&gt;&gt;&gt; sorted(vals, reverse=True)\n[2, 1]</pre></dd></dl></html>'''
    snapshot = tmp_path/'page.html'
    snapshot.write_bytes(raw)
    doc = extract_document(raw.decode(), 'https://example.org/sort', 'demo-1.0-docs')
    chunk = next(x for x in chunk_document(doc) if 'sorted(vals' in x['text'])
    chunk.update({'raw_file': str(snapshot), 'raw_sha256': hashlib.sha256(raw).hexdigest(),
                  'decision': 'eligible', 'benchmark_overlap_check_status': 'checked',
                  'version_check_status': 'runtime_minor_matches_document', 'training_query_ids': ['train-1']})
    pool = tmp_path/'pool.jsonl'
    pool.write_text(json.dumps(chunk)+'\n', encoding='utf8')
    root = Path(__file__).parents[1]
    candidates = tmp_path/'candidates'
    subprocess.run([sys.executable, '-B', str(root/'scripts'/'prepare_document_repairs.py'),
                    '--pool', str(pool), '--output', str(candidates), '--recover-context', '--matched-only'], check=True)
    sample = json.loads((candidates/'samples.jsonl').read_text(encoding='utf8'))
    test = json.loads((candidates/'tests.jsonl').read_text(encoding='utf8'))
    namespace = {}
    exec(sample['completion'], namespace)
    exec(test['hidden_tests'][0], namespace)
    checks = tmp_path/'checks.jsonl'
    checks.write_text(json.dumps({'task_id': sample['task_id'], 'status': 'passed'})+'\n', encoding='utf8')
    exported = tmp_path/'sft'
    subprocess.run([sys.executable, '-B', str(root/'scripts'/'export_verified_document_sft.py'),
                    '--candidates', str(candidates/'candidates.jsonl'), '--checks', str(checks),
                    '--output', str(exported)], check=True)
    row = json.loads((exported/'sft.jsonl').read_text(encoding='utf8'))
    assert row['answer_text'] == 'result = sorted(vals, reverse=True)'
    assert row['source_url'] == chunk['source_url']


def test_numeric_output_fallback_preserves_shape_and_type():
    import doctest
    import importlib.util

    path = Path(__file__).parents[1]/'scripts'/'prepare_numeric_doctest_checks.py'
    spec = importlib.util.spec_from_file_location('numeric_doctest_checks', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    namespace = {'checker': doctest.OutputChecker(),
                 'flags': doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS}
    exec(module.NUMERIC_FALLBACK, namespace)
    equal = namespace['semantic_equal']
    assert equal('array([ 1.41421356,  2.23606798])', 'array([1.41421356, 2.23606798])')
    assert not equal('array([1, 2])', 'array([1., 2.])')
    assert not equal('array([1, 2])', 'array([[1, 2]])')
    assert not equal('array([1000000000, 2])', 'array([1000000001, 2])')
