"""Regression checks for feedback-driven page selection and signature matching."""
import importlib.util
import json
import sys
from pathlib import Path
import zlib

from searchdata.inventory import parse_inventory


spec = importlib.util.spec_from_file_location('feedback_crawl', Path(__file__).parents[1] / 'scripts' / 'run_feedback_crawl.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_auth_failure_is_distinguished_from_bad_response():
    assert module.provider_auth_failure(ValueError('Teacher HTTP 403; attempt retained'))
    assert module.provider_auth_failure(ValueError('Teacher HTTP 401; attempt retained'))
    assert not module.provider_auth_failure(ValueError('Teacher HTTP 503; attempt retained'))
    assert not module.provider_auth_failure(ValueError('invalid model response'))


def test_signature_matches_definition_not_incidental_mention():
    real = {'heading_path': ['String Methods', 'str.count(sub[, start[, end]])¶']}
    incidental = {'heading_path': ['String Methods', 'Other details'], 'text': 'str.count is mentioned'}
    assert module.matches_signature(real, 'str.count')
    assert not module.matches_signature(incidental, 'str.count')
    assert not module.matches_signature(real, 'str.coun')
    qualified = {'heading_path': ['GroupBy', 'DataFrameGroupBy.apply(func, *args)¶']}
    assert module.matches_signature(qualified, 'pandas.core.groupby.DataFrameGroupBy.apply')
    assert not module.matches_signature(qualified, 'pandas.core.groupby.SeriesGroupBy.apply')
    parameter = {'heading_path': ['numpy.all#', 'axis None or int, optional']}
    assert module.matches_signature(parameter, 'numpy.all')
    assert not module.matches_signature(parameter, 'numpy.allclose')
    old_pool = {'doc_id': 'numpy.allclose', 'signature': 'numpy.allclose(a, b, rtol=1e-5)'}
    assert module.matches_signature(old_pool, 'numpy.allclose')
    assert not module.matches_signature(old_pool, 'numpy.all')


def test_selection_uses_uncovered_tasks_after_previous_round():
    base = 'https://docs.python.org/3.13/library/'
    plans = [
        {'task_id': 1, 'contexts': [{'source_url': base + 'a.html'}, {'source_url': base + 'b.html'}]},
        {'task_id': 2, 'contexts': [{'source_url': base + 'a.html'}]},
        {'task_id': 3, 'contexts': [{'source_url': base + 'b.html'}]},
    ]
    first = module.plan_pages(plans, set(), set(), 1)
    assert first[0]['url'] == base + 'a.html'
    second = module.plan_pages(plans, {base + 'a.html'}, {'1', '2'}, 1)
    assert second[0]['url'] == base + 'b.html'
    assert second[0]['uncovered_training_tasks'] == ['3']


def test_multi_symbol_task_not_complete_until_each_planned_symbol_is_found():
    plans = [{'task_id': 1, 'contexts': [{'source_url': 'https://example.org/a', 'planner_api': 'm.a'},
                                        {'source_url': 'https://example.org/b', 'planner_api': 'm.b'}]}]
    first = [{'source_url': 'https://example.org/a', 'heading_path': ['m.a(x)']}]
    partial, complete = module.evaluate_plan_coverage(plans, first)
    assert partial == {'1'} and complete == set()
    second = first + [{'source_url': 'https://example.org/b', 'heading_path': ['m.b(x)']}]
    assert module.evaluate_plan_coverage(plans, second) == ({'1'}, {'1'})


def test_existing_matching_document_avoids_a_redundant_crawl(tmp_path, monkeypatch):
    url = 'https://docs.python.org/3.13/library/math.html'
    plan = tmp_path/'plan.jsonl'
    plan.write_text(json.dumps({'task_id': 1, 'question_text': 'square root',
        'contexts': [{'source_url': url, 'planner_api': 'math.sqrt'}]})+'\n', encoding='utf8')
    existing = tmp_path/'existing.jsonl'
    existing.write_text(json.dumps({'source_url': url, 'source_version': 'Python-3.13-docs',
                                    'heading_path': ['math.sqrt(x)']})+'\n', encoding='utf8')
    run = tmp_path/'run'
    monkeypatch.setattr(sys, 'argv', ['feedback', '--plan', str(plan), '--run', str(run),
        '--data-root', str(tmp_path/'data'), '--existing-chunks', str(existing),
        '--source-version', 'Python-3.13-docs'])
    module.main()
    summary = json.loads((run/'summary.json').read_text(encoding='utf8'))
    assert summary['existing_pages'] == 1 and summary['collected_pages'] == 0
    assert summary['tasks_with_all_proposed_symbols'] == 1


def test_inventory_only_returns_python_symbols_in_documentation_scope():
    header = b'# Sphinx inventory version 2\n# Project: Python\n# Version: 3.13\n# The remainder is compressed\n'
    entries = (b'itertools.count py:function 1 library/itertools.html#$ -\n'
               b'outside py:function 1 https://example.org/not-allowed.html -\n'
               b'guide std:doc 1 tutorial/index.html -\n')
    index = parse_inventory(header + zlib.compress(entries), 'https://docs.python.org/3.13/')
    assert index == {'itertools.count': 'https://docs.python.org/3.13/library/itertools.html'}


def test_configured_documentation_scope():
    base = 'https://numpy.org/doc/1.26/'
    header = b'# Sphinx inventory version 2\n# Project: NumPy\n# Version: 1.26\n# The remainder is compressed\n'
    entries = (b'numpy.mean py:function 1 reference/generated/numpy.mean.html#$ -\n'
               b'outside py:function 1 https://numpy.org/other/page.html -\n')
    index = parse_inventory(header + zlib.compress(entries), base)
    assert index == {'numpy.mean': base + 'reference/generated/numpy.mean.html'}
    plans = [{'task_id': 1, 'contexts': [{'source_url': index['numpy.mean']}]}]
    assert module.plan_pages(plans, set(), set(), 1, 'numpy.org', '/doc/1.26/')[0]['url'] == index['numpy.mean']


def test_resume_stops_when_previous_round_matched_every_input(tmp_path, monkeypatch):
    url = 'https://docs.python.org/3.13/library/math.html'
    plan = tmp_path/'plan.jsonl'
    plan.write_text(json.dumps({'task_id':1, 'question_text':'Compute a square root',
        'contexts':[{'source_url':url, 'planner_api':'math.sqrt'}]})+'\n', encoding='utf8')
    run = tmp_path/'run1'
    run.mkdir()
    (run/'round-1-decisions.jsonl').write_text(json.dumps({'url':url, 'round':1})+'\n', encoding='utf8')
    collection = tmp_path/'data'/'collections'/'feedback-crawl-run1-r1'
    collection.mkdir(parents=True)
    (collection/'corpus.jsonl').write_text(json.dumps({'source_url':url})+'\n', encoding='utf8')
    (collection/'chunks.jsonl').write_text(json.dumps({'source_url':url, 'heading_path':['math.sqrt(x)']})+'\n', encoding='utf8')
    monkeypatch.setattr(sys, 'argv', ['feedback', '--resume', '--plan', str(plan), '--run', str(run),
                                     '--data-root', str(tmp_path/'data'), '--rounds', '2'])
    module.main()
    summary = json.loads((run/'summary.json').read_text(encoding='utf8'))
    assert summary['stop_reason'] == 'all_tasks_have_signature_matches'
    assert summary['completed_rounds'] == 1
