"""Create paired doctest checks with a numeric-literal fallback inside the sandbox."""
import argparse
import json
from pathlib import Path

NUMERIC_FALLBACK = '''
import ast
import math

def _numeric_literal(text):
    text = text.strip()
    if text.startswith('array(') and text.endswith(')'):
        expression = ast.parse(text, mode='eval').body
        if not (isinstance(expression, ast.Call) and isinstance(expression.func, ast.Name)
                and expression.func.id == 'array' and len(expression.args) == 1 and not expression.keywords):
            raise ValueError('unsupported array representation')
        value = ast.literal_eval(expression.args[0])
    else:
        value = ast.literal_eval(text)
    import numpy as np
    arr = np.asarray(value)
    if arr.dtype.kind not in 'iufc' or arr.size == 0:
        raise ValueError('expected numeric scalar or array')
    return arr

def semantic_equal(left, right):
    if checker.check_output(left, right, flags):
        return True
    try:
        import numpy as np
        a, b = _numeric_literal(left), _numeric_literal(right)
        if a.shape != b.shape or a.dtype.kind != b.dtype.kind:
            return False
        if a.dtype.kind in 'iu':
            return bool(np.array_equal(a, b))
        return bool(np.allclose(a, b, rtol=1e-7, atol=1e-8, equal_nan=True))
    except (ValueError, TypeError, SyntaxError, OverflowError):
        return False
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tests', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.tests.read_text(encoding='utf8').splitlines() if line.strip()]
    old = "assert checker.check_output(expected, observed(correct), flags), 'reference_doctest_mismatch'"
    old_negative = "assert not checker.check_output(expected, before, flags), 'mutation_preserved_behavior'"
    for row in rows:
        if len(row['hidden_tests']) != 1:
            raise ValueError('Expected exactly one source-check program')
        check = row['hidden_tests'][0]
        if check.count(old) != 1 or check.count(old_negative) != 1:
            raise ValueError('Unexpected source-check program')
        row['hidden_tests'][0] = check.replace(old, NUMERIC_FALLBACK + "\nassert semantic_equal(expected, observed(correct)), 'reference_doctest_mismatch'").replace(
            old_negative, "assert not semantic_equal(expected, before), 'mutation_preserved_behavior'")
    with args.output.open('x', encoding='utf8') as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False)+'\n')


if __name__ == '__main__':
    main()
