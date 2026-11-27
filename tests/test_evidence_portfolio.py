from searchdata.portfolio import select_evidence_portfolio


def test_portfolio_prefers_new_demand_over_redundant_evidence():
    decisions = [{'pages': ['a', 'b']}, {'pages': ['c']}]
    chosen, trace = select_evidence_portfolio(decisions, {'a', 'b', 'c'}, set(), 2)
    assert chosen == ['a', 'c']
    assert all(row['marginal_gain'] > 0 for row in trace)


def test_existing_evidence_changes_next_decision_and_no_fill_without_support():
    decisions = [{'pages': ['a', 'b']}, {'pages': ['c']}]
    chosen, _ = select_evidence_portfolio(decisions, {'b', 'c', 'unsupported'}, {'a'}, 3)
    assert chosen == ['c', 'b']
