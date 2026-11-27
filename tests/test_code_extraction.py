"""Check the supplementary formatting rule without changing the primary protocol."""
from scripts.evaluate_mbpp_wsl import extract_code


def test_unpaired_trailing_fence_requires_explicit_opt_in():
    text = 'def answer():\n    return 42\n```\n'
    assert extract_code(text) == text
    assert extract_code(text, strip_lone_trailing_fence=True) == 'def answer():\n    return 42\n'


def test_supplement_preserves_regular_fence_and_nontrailing_marker():
    fenced = 'Here is the code:\n```python\ndef answer():\n    return 42\n```\n'
    assert extract_code(fenced, True) == 'def answer():\n    return 42\n'
    unpaired = '```\ndef answer():\n    return 42\n'
    assert extract_code(unpaired, True) == unpaired
