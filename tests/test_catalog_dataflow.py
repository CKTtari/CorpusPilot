import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location('catalog_flow', Path(__file__).parents[1]/'scripts'/'run_catalog_dataflow.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_selected_catalog_sources_launch_independent_stages(tmp_path, monkeypatch):
    catalog = tmp_path/'catalog.json'
    catalog.write_text(json.dumps({'sources':[{'id':'forum','kind':'community_search',
        'site':'stackoverflow','endpoint':'https://example.org/search'}]}), encoding='utf8')
    failures = tmp_path/'failures.jsonl'
    failures.write_text('{"task_id": "1"}\n', encoding='utf8')
    env = tmp_path/'example.env'
    env.write_text('', encoding='utf8')
    output = tmp_path/'run'
    invoked = []

    def fake_run(command, **kwargs):
        invoked.append(command[3])
        if command[3].endswith('plan_catalog_sources.py'):
            path = Path(command[command.index('--output')+1])
            path.mkdir()
            (path/'decisions.jsonl').write_text(json.dumps({'task_id':'1','source_ids':['forum']})+'\n', encoding='utf8')
        return SimpleNamespace(returncode=0)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module.subprocess, 'run', fake_run)
    monkeypatch.setattr(sys, 'argv', ['flow', '--failures', str(failures), '--catalog', str(catalog),
                                     '--env', str(env), '--output', str(output), '--data-root', str(tmp_path/'data')])
    module.main()
    report = json.loads((output/'summary.json').read_text(encoding='utf8'))
    assert set(x['stage'] for x in report['stages']) == {'plan','crawl','datasets','community-forum'}
    assert len(invoked) == 4
