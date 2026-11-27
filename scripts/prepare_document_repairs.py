"""Generate execution-checkable repair candidates from selected document chunks."""
import argparse
import ast
import doctest
import hashlib
import json
from pathlib import Path
from lxml import html

from document_repair_primitives import CHECK, mutation_candidates, slice_fixture
from searchdata.structured import extract_document


def load(path):
    if path.is_dir() or path.suffix.lower() == '.parquet':
        import pyarrow.dataset as ds
        return ds.dataset(path, format='parquet', exclude_invalid_files=True).to_table().to_pylist()
    with path.open(encoding='utf8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    with path.open('x', encoding='utf8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')


def document_imports(source):
    """Collect unambiguous explicit imports from the same hashed HTML snapshot."""
    path = Path(source.get('raw_file', ''))
    if not path.is_file():
        return {}
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != source['raw_sha256']:
        raise ValueError(f"Snapshot hash mismatch: {source['doc_id']}")
    tree = html.fromstring(raw)
    imports = {}
    for pre in tree.xpath('//pre'):
        for line in pre.text_content().splitlines():
            line = line.strip()
            if line.startswith('>>> '):
                line = line[4:]
            try:
                parsed = ast.parse(line).body
            except SyntaxError:
                continue
            if len(parsed) != 1 or not isinstance(parsed[0], (ast.Import, ast.ImportFrom)):
                continue
            node = parsed[0]
            if isinstance(node, ast.ImportFrom) and (node.level or any(a.name == '*' for a in node.names)):
                continue
            for alias in node.names:
                name = alias.asname or (alias.name.split('.')[0] if isinstance(node, ast.Import) else alias.name)
                imports.setdefault(name, set()).add(ast.unparse(node))
    return {name: next(iter(values)) for name, values in imports.items() if len(values) == 1}


def make_candidates(rows, per_chunk, recover_imports=False, matched_only=False, setup='', setup_source=None,
                    recover_context=False, variants_per_example=1):
    parser = doctest.DocTestParser()
    seen = set()
    import_cache = {}
    document_cache = {}
    for source in rows:
        if source.get('decision') != 'eligible' or source.get('benchmark_overlap_check_status') != 'checked':
            continue
        if matched_only and not source.get('training_query_ids'):
            continue
        if any(not source.get(key) for key in ('doc_id', 'source_url', 'raw_sha256', 'source_version', 'text')):
            continue
        if recover_imports:
            snapshot = source['raw_sha256']
            if snapshot not in import_cache:
                import_cache[snapshot] = document_imports(source)
            available_imports = import_cache[snapshot]
        else:
            available_imports = {}
        preceding, context_blocks = '', []
        if recover_context and source.get('raw_file') and source.get('block_ids'):
            snapshot = source['raw_sha256']
            if snapshot not in document_cache:
                raw = Path(source['raw_file']).read_bytes()
                if hashlib.sha256(raw).hexdigest() != snapshot:
                    raise ValueError(f"Snapshot hash mismatch: {source['doc_id']}")
                document_cache[snapshot] = extract_document(raw.decode('utf8', errors='replace'),
                                                            source['source_url'], source['source_version'])['blocks']
            for block in document_cache[snapshot]:
                if block['block_id'] in source['block_ids']:
                    break
                if block['kind'] == 'code' and block['heading_path'] == source.get('heading_path'):
                    try:
                        prior_examples = parser.get_examples(block['text'])
                    except ValueError:
                        continue
                    preceding += ''.join(example.source for example in prior_examples)
                    if prior_examples:
                        context_blocks.append(block['block_id'])
        try:
            examples = parser.get_examples(source['text'])
        except ValueError:
            continue
        previous, count = [], 0
        for example in examples:
            fixture = setup + ('\n' if setup and not setup.endswith('\n') else '') + ''.join(previous)
            previous.append(example.source)
            if example.exc_msg or not example.want.strip():
                continue
            try:
                expression = ast.unparse(ast.parse(example.source.strip(), mode='eval'))
                variants = mutation_candidates(expression)[:variants_per_example]
            except (SyntaxError, ValueError):
                continue
            if not variants:
                continue
            try:
                code_tree = ast.parse(fixture + '\n' + expression)
                names = {node.id for node in ast.walk(code_tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
            except SyntaxError:
                names = set()
            imports = sorted({available_imports[name] for name in names if name in available_imports})
            if imports:
                fixture = '\n'.join(imports) + '\n' + fixture
            if recover_context and preceding:
                try:
                    context = '\n'.join(imports) + '\n' + setup + '\n' + preceding + ''.join(previous[:-1])
                    fixture = slice_fixture(context, expression)
                except SyntaxError:
                    pass
            for broken, kind in variants:
                key = hashlib.sha256((source['doc_id'] + '\n' + fixture + '\n' + expression + '\n' + broken).encode()).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                yield {'task_id': len(seen), 'query_id': 'document-repair-' + key[:20],
                       'doc_id': source['doc_id'], 'source_url': source['source_url'],
                       'snapshot_sha256': source['raw_sha256'], 'version': source['source_version'],
                       'version_check_status': source.get('version_check_status', 'not_checked'),
                       'benchmark_overlap_check_status': source.get('benchmark_overlap_check_status'),
                       'training_query_ids': source.get('training_query_ids') or [],
                       'recovered_imports': imports,
                       'setup_source': setup_source,
                       'context_blocks': context_blocks,
                       'fixture': fixture, 'expected': example.want.strip('\n'),
                       'correct': expression, 'broken': broken, 'mutation': kind}
                count += 1
                if count >= per_chunk:
                    break
            if count >= per_chunk:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--per-chunk', type=int, default=8)
    parser.add_argument('--variants-per-example', type=int, default=1)
    parser.add_argument('--recover-imports', action='store_true', help='Recover explicit imports from the same verified snapshot')
    parser.add_argument('--matched-only', action='store_true', help='Require a recorded match to training-side search demand')
    parser.add_argument('--setup-file', type=Path, help='Configured execution setup, used inside the sandbox')
    parser.add_argument('--recover-context', action='store_true', help='Recover statically needed setup from preceding code blocks under the same definition')
    args = parser.parse_args()
    if args.per_chunk < 1 or args.variants_per_example < 1:
        raise ValueError('Candidate limits must be positive')
    setup = args.setup_file.read_text(encoding='utf8') if args.setup_file else ''
    setup_source = ({'path': str(args.setup_file), 'sha256': hashlib.sha256(setup.encode()).hexdigest()}
                    if args.setup_file else None)
    rows = list(make_candidates(load(args.pool), args.per_chunk, args.recover_imports, args.matched_only,
                                setup, setup_source, args.recover_context, args.variants_per_example))
    samples = [{'task_id': row['task_id'], 'completion': '\n'.join(
        f'{key} = {row[key]!r}' for key in ('fixture', 'expected', 'correct', 'broken'))} for row in rows]
    tests = [{'task_id': row['task_id'], 'test_setup_code': '', 'hidden_tests': [CHECK]} for row in rows]
    args.output.mkdir(parents=True, exist_ok=False)
    for name, records in [('candidates', rows), ('samples', samples), ('tests', tests)]:
        write_jsonl(args.output / f'{name}.jsonl', records)
    print(json.dumps({'candidates': len(rows), 'chunks': len({x['doc_id'] for x in rows})}))


if __name__ == '__main__':
    main()
