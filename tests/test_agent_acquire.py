import pytest

from searchdata.agent_acquire import search_params, validate_plan


def test_accepts_bounded_plain_searches():
    plan = {'searches': [{'keyword': 'retriever error', 'reason': 'Search for retrieval failures'}]}
    assert validate_plan(plan) == plan['searches']


def test_advanced_search_uses_documented_query_parameter():
    params = search_params('retriever', 10, 20)
    assert params['q'] == 'retriever'
    assert 'intitle' not in params
    assert params['todate'] == 19


@pytest.mark.parametrize('searches', [
    [],
    [{'keyword': 'https://example.com', 'reason': 'A sufficiently long reason'}],
    [{'keyword': 'retriever', 'reason': 'short'}],
    [{'keyword': 'cache', 'reason': 'A sufficiently long reason'},
     {'keyword': 'CACHE', 'reason': 'Another sufficiently long reason'}],
    [{'keyword': str(n), 'reason': 'A sufficiently long reason'} for n in range(4)],
])
def test_rejects_out_of_scope_plans(searches):
    with pytest.raises(ValueError):
        validate_plan({'searches': searches})
