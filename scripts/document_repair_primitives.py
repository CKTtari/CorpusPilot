"""Execution checks and syntax-aware mutations for document examples."""
import ast
from copy import deepcopy

CHECK = "import contextlib\nimport doctest\nimport io\n\ndef observed(expr):\n    vars_for_example = {}\n    with contextlib.redirect_stdout(io.StringIO()):\n        exec(compile(fixture, '<public doc setup>', 'exec'), vars_for_example)\n    with contextlib.redirect_stdout(io.StringIO()) as result:\n        exec(compile(expr, '<public doc example>', 'single'), vars_for_example)\n    return result.getvalue()\n\nchecker = doctest.OutputChecker()\nflags = doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS\nassert checker.check_output(expected, observed(correct), flags), 'reference_doctest_mismatch'\ntry:\n    before = observed(broken)\nexcept Exception:\n    print('DS1000_REPAIR_NEGATIVE_EXCEPTION')\nelse:\n    assert not checker.check_output(expected, before, flags), 'mutation_preserved_behavior'\n    print('DS1000_REPAIR_NEGATIVE_WRONG_VALUE')\n"

def mutation_candidates(expression, target_name=None):
    tree = ast.parse(expression, mode='eval')
    swaps = {'ascending': {True: False, False: True}, 'axis': {0: 1, 1: 0}, 'order': {'C': 'F', 'F': 'C'}, 'how': {'inner': 'outer', 'outer': 'inner', 'left': 'right', 'right': 'left'}, 'keep': {'first': 'last', 'last': 'first'}, 'dropna': {True: False, False: True}, 'side': {'left': 'right', 'right': 'left'}, 'method': {'ffill': 'bfill', 'bfill': 'ffill'}, 'normalize': {True: False, False: True}, 'sort': {True: False, False: True}, 'ignore_index': {True: False, False: True}, 'keepdims': {True: False, False: True}, 'endpoint': {True: False, False: True}, 'right': {True: False, False: True}}
    calls = [(idx, node) for idx, node in enumerate(ast.walk(tree)) if isinstance(node, ast.Call) and (target_name is None or getattr(node.func, 'attr', getattr(node.func, 'id', None)) == target_name)]
    variants = []
    for node_index, node in calls:
        for kw_index, kw in enumerate(node.keywords):
            literal = kw.value.value if isinstance(kw.value, ast.Constant) else None
            if isinstance(literal, (bool, int, str)) and literal in swaps.get(kw.arg, ()):
                altered = deepcopy(tree)
                altered_node = list(ast.walk(altered))[node_index]
                altered_node.keywords[kw_index].value = ast.Constant(swaps[kw.arg][literal])
                variants.append((ast.unparse(altered), f'flip_{kw.arg}'))
    for node_index, node in calls:
        if node.keywords and all((kw.arg for kw in node.keywords)):
            for kw_index in reversed(range(len(node.keywords))):
                altered = deepcopy(tree)
                dropped = list(ast.walk(altered))[node_index].keywords.pop(kw_index)
                variants.append((ast.unparse(altered), f'drop_{dropped.arg}'))
        for arg_index, argument in enumerate(node.args):
            if isinstance(argument, ast.Constant) and type(argument.value) is int and (argument.value in (0, 1)):
                altered = deepcopy(tree)
                list(ast.walk(altered))[node_index].args[arg_index].value = 1 - argument.value
                variants.append((ast.unparse(altered), 'flip_integer_argument'))
    return list(dict.fromkeys(variants))

def slice_fixture(fixture, expression):
    """Retain preceding simple assignments/imports required by the target expression.

    Execution remains the acceptance check: static slicing cannot infer every
    mutation, external dependency or dynamic name lookup in documentation.
    """
    tree = ast.parse(fixture)
    needed = {n.id for n in ast.walk(ast.parse(expression, mode='eval')) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    selected = []
    for statement in reversed(tree.body):
        if isinstance(statement, ast.Import):
            assigned = {a.asname or a.name.split('.')[0] for a in statement.names}
        elif isinstance(statement, ast.ImportFrom):
            assigned = {a.asname or a.name for a in statement.names}
        elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            if not all((isinstance(t, ast.Name) for t in targets)):
                continue
            assigned = {t.id for t in targets}
        else:
            continue
        if assigned & needed:
            needed.difference_update(assigned)
            needed.update((n.id for n in ast.walk(statement) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)))
            selected.append(statement)
    return '\n'.join((ast.unparse(node) for node in reversed(selected))) + '\n'
