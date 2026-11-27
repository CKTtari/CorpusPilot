"""Run catalog planning, document crawls, dataset search and community search from task failures."""
import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--failures', required=True, type=Path)
    p.add_argument('--catalog', required=True, type=Path)
    p.add_argument('--env', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--data-root', required=True, type=Path)
    p.add_argument('--rounds', type=int, default=2)
    p.add_argument('--pages-per-round', type=int, default=2)
    p.add_argument('--max-queries', type=int, default=20)
    p.add_argument('--decisions', type=Path, help='Resume from existing catalog decisions')
    p.add_argument('--crawls-summary', type=Path, help='Resume processing from a completed crawl summary')
    p.add_argument('--existing-chunks', type=Path, action='append', default=[], help='Previously indexed versioned chunks')
    p.add_argument('--community-summary', action='append', default=[], metavar='SOURCE=PATH', help='Reuse a completed community search')
    p.add_argument('--reference', nargs=2, action='append', default=[], metavar=('PARQUET', 'COLUMN'))
    p.add_argument('--reference-jsonl', nargs=2, action='append', default=[], metavar=('PATH', 'FIELD'))
    p.add_argument('--wsl-distribution', help='WSL distro for Spark document processing')
    p.add_argument('--spark-home-wsl', help='Spark home inside WSL')
    p.add_argument('--java-home-wsl', help='Java home inside WSL')
    p.add_argument('--spark-submit', help='Local spark-submit executable (alternative to the WSL options)')
    args = p.parse_args()
    reused_community = {}
    for item in args.community_summary:
        if '=' not in item:
            raise ValueError('Community summaries must be SOURCE=PATH')
        source_id, path = item.split('=', 1)
        if not source_id or not Path(path).is_file() or source_id in reused_community:
            raise ValueError('Community summary must have a unique source ID and existing path')
        reused_community[source_id] = path
    sources = json.loads(args.catalog.read_text(encoding='utf8'))['sources']
    source_by_id = {s['id']: s for s in sources}
    with args.failures.open(encoding='utf8') as stream:
        failure_by_id = {str(row['task_id']): row for line in stream if line.strip() for row in [json.loads(line)]}
    if len({x['id'] for x in sources}) != len(sources) or any(not re.fullmatch(r'[A-Za-z0-9_-]+', x['id']) for x in sources):
        raise ValueError('Catalog source IDs must be unique and path-safe')
    spark_options = (args.wsl_distribution, args.spark_home_wsl, args.java_home_wsl)
    if any(spark_options) and not all(spark_options):
        raise ValueError('Specify WSL distribution, Spark home and Java home together')
    if args.spark_submit and any(spark_options):
        raise ValueError('Choose either local spark-submit or WSL')
    args.output.mkdir(parents=True, exist_ok=False)
    runtime = Path('.runtime/tmp').resolve()
    runtime.mkdir(parents=True, exist_ok=True)
    child_env = dict(os.environ, TEMP=str(runtime), TMP=str(runtime), TMPDIR=str(runtime), PYTHONDONTWRITEBYTECODE='1')
    src = str((Path.cwd()/'src').resolve())
    child_env['PYTHONPATH'] = src + os.pathsep + child_env.get('PYTHONPATH', '')

    def run(name, command):
        with (args.output/f'{name}.log').open('x', encoding='utf8') as log:
            try:
                exit_code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=child_env).returncode
            except OSError as exc:
                log.write(f'Could not start stage: {type(exc).__name__}\n')
                exit_code = 127
        result = {'stage':name, 'exit_code':exit_code, 'log':str(args.output/f'{name}.log')}
        print(json.dumps(result), flush=True)
        return result

    py = [sys.executable, '-B', '-u']
    if args.decisions:
        decisions = args.decisions
        plan = {'stage':'plan', 'exit_code':0, 'source':'existing_decisions', 'path':str(decisions)}
    else:
        plan_dir = args.output/'plan'
        plan = run('plan', py + ['scripts/plan_catalog_sources.py', '--failures', str(args.failures), '--catalog', str(args.catalog),
                                 '--env', str(args.env), '--output', str(plan_dir)])
        if plan['exit_code'] != 0:
            (args.output/'summary.json').write_text(json.dumps({'stages':[plan]}, indent=2), encoding='utf8')
            raise RuntimeError('Source planning failed; see retained log')
        decisions = plan_dir/'decisions.jsonl'
    with decisions.open(encoding='utf8') as f:
        decision_rows = [json.loads(line) for line in f if line.strip()]
        chosen = {source for row in decision_rows for source in row.get('source_ids', [])}
    commands = [
        ('datasets', py + ['scripts/search_selected_datasets.py', '--failures', str(args.failures), '--decisions', str(decisions),
            '--catalog', str(args.catalog), '--output', str(args.output/'datasets')])]
    if not args.crawls_summary:
        crawl_command = py + ['scripts/run_catalog_feedback_crawls.py', '--failures', str(args.failures), '--decisions', str(decisions),
            '--catalog', str(args.catalog), '--env', str(args.env), '--output', str(args.output/'crawls'),
            '--data-root', str(args.data_root), '--rounds', str(args.rounds), '--pages-per-round', str(args.pages_per_round)]
        for existing in args.existing_chunks:
            crawl_command += ['--existing-chunks', str(existing)]
        commands.append(('crawl', crawl_command))
    for source in sources:
        if source.get('kind') == 'community_search' and source['id'] in chosen and source['id'] not in reused_community:
            commands.append(('community-'+source['id'], py + ['scripts/search_catalog_queries.py', '--decisions', str(decisions),
                '--source-id', source['id'], '--output', str(args.output/('community-'+source['id'])),
                '--site', source['site'], '--endpoint', source['endpoint'], '--max-queries', str(args.max_queries)]))
    with ThreadPoolExecutor(max_workers=len(commands)) as executor:
        stages = list(executor.map(lambda item: run(*item), commands))
    if args.crawls_summary:
        stages.append({'stage':'crawl', 'exit_code':0, 'source':'existing_summary', 'path':str(args.crawls_summary)})
    for source_id, path in reused_community.items():
        stages.append({'stage':'community-'+source_id, 'exit_code':0, 'source':'existing_summary', 'path':path})
    source_summary = args.crawls_summary or args.output/'crawls'/'summary.json'
    if source_summary.is_file():
        crawls = json.loads(source_summary.read_text(encoding='utf8'))['source_attempts']
        for source in crawls:
            if source['status'] != 'completed':
                continue
            source_id = source['source_id']
            crawl = Path(source['output'])
            if (crawl/'documents.jsonl').is_file() and (crawl/'documents.jsonl').stat().st_size == 0:
                stages.append({'stage': 'stage-'+source_id, 'exit_code': 0, 'source': 'no_new_documents'})
                continue
            staged = args.output/('staged-'+source_id)
            cmd = py + ['scripts/stage_feedback_crawl.py', '--crawl', str(crawl), '--plan', str(crawl/'effective-plans.jsonl'), '--output', str(staged)]
            package = source_by_id.get(source_id, {}).get('package')
            linked_tasks = [failure_by_id.get(str(row['task_id']), {}) for row in decision_rows if source_id in row.get('source_ids', [])]
            requirements = [[item for item in task.get('source_requirements', [])
                             if item.get('package') == package and item.get('evidence_url') and item.get('minimum_version')]
                            for task in linked_tasks]
            targets = {item['minimum_version'] for group in requirements for item in group}
            if package and requirements and all(requirements) and len(targets) == 1:
                cmd += ['--target-version', next(iter(targets))]
            for ref in args.reference:
                cmd += ['--reference', *ref]
            for ref in args.reference_jsonl:
                cmd += ['--reference-jsonl', *ref]
            stage = run('stage-'+source_id, cmd)
            stages.append(stage)
            if stage['exit_code'] != 0 or not (all(spark_options) or args.spark_submit):
                continue
            if args.spark_submit:
                spark_output = args.output/('spark-'+source_id)
                spark_cmd = [args.spark_submit, 'scripts/spark_midtraining_documents.py',
                             str(staged/'chunks.jsonl'), str(staged/'snapshots.jsonl'), str(staged/'hits.jsonl'),
                             str(spark_output), '--output-format', 'parquet']
                stages.append(run('spark-'+source_id, spark_cmd))
                continue
            def wsl_path(path):
                return subprocess.check_output(['wsl.exe','-d',args.wsl_distribution,'--','wslpath','-a',path.resolve().as_posix()],
                                               encoding='utf-8', errors='replace', stderr=subprocess.PIPE, env=child_env).strip()
            try:
                base = wsl_path(Path.cwd())
                spark_run = args.output/('spark-'+source_id)
                spark_cmd = ['wsl.exe','-d',args.wsl_distribution,'--','bash',base+'/scripts/run_spark_feedback_gate.sh',
                             args.spark_home_wsl,args.java_home_wsl,wsl_path(staged/'chunks.jsonl'),wsl_path(staged/'snapshots.jsonl'),
                             wsl_path(staged/'hits.jsonl'),wsl_path(spark_run),'--document-pool','--parquet']
            except (OSError, subprocess.CalledProcessError) as exc:
                stages.append({'stage':'spark-'+source_id, 'exit_code':1, 'error':type(exc).__name__})
                continue
            stages.append(run('spark-'+source_id, spark_cmd))
    report = {'stages':[plan, *stages], 'selected_sources':sorted(chosen),
              'scope':'Catalog planning, parallel candidate acquisition and optional Spark document processing. Final quality review and model training are separate.'}
    (args.output/'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
