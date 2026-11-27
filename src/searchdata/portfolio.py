"""Budgeted evidence selection with diminishing returns per demand."""
import math
from collections import Counter


def select_evidence_portfolio(decisions, eligible, available, budget, explicit_counts=None):
    """Greedily maximize sum(log(1 + evidence pages)) over distinct demands.

    A demand contributes even if earlier rounds already added evidence, but
    each additional page contributes less. Inputs are model relevance
    judgments, not evaluation labels.
    """
    if budget < 0:
        raise ValueError('budget must be non-negative')
    candidates = set(eligible) - set(available)
    demands = [set(row.get('pages', [])) for row in decisions]
    covered = [len(pages & set(available)) for pages in demands]
    explicit_counts = explicit_counts or Counter()
    chosen, trace = [], []
    while candidates and len(chosen) < budget:
        gains = {}
        for candidate in candidates:
            gain = sum(math.log1p(count + 1) - math.log1p(count)
                       for pages, count in zip(demands, covered) if candidate in pages)
            if gain > 0:
                gains[candidate] = gain
        if not gains:
            break
        best = min(gains, key=lambda page: (-gains[page], -explicit_counts.get(page, 0), page))
        chosen.append(best)
        trace.append({'page': best, 'marginal_gain': gains[best]})
        for i, pages in enumerate(demands):
            if best in pages:
                covered[i] += 1
        candidates.remove(best)
    return chosen, trace
