"""
Unit tests for association rule metric calculations (Support, Confidence, Lift).
Part of Work Order W1 (II.12 RAG Constraint Mining).
"""

import pytest
from src.dsl.metrics import compute_itemset_support, compute_rule_metrics


def test_itemset_support_basic():
    transactions = [
        {"A", "B", "C"},
        {"A", "B"},
        {"A", "C"},
        {"B", "D"},
    ]
    # Total transactions = 4
    # {A} appears in 3 transactions -> supp = 3/4 = 0.75
    assert compute_itemset_support({"A"}, transactions) == 0.75
    # {A, B} appears in 2 transactions -> supp = 2/4 = 0.50
    assert compute_itemset_support({"A", "B"}, transactions) == 0.50
    # {D} appears in 1 transaction -> supp = 1/4 = 0.25
    assert compute_itemset_support({"D"}, transactions) == 0.25
    # {E} appears in 0 transactions -> supp = 0.0
    assert compute_itemset_support({"E"}, transactions) == 0.0


def test_rule_metrics_basic():
    transactions = [
        {"A", "B", "C"},
        {"A", "B"},
        {"A", "C"},
        {"B", "D"},
    ]
    # Rule {A} => {B}
    # supp(A) = 3/4 = 0.75
    # supp(B) = 3/4 = 0.75
    # supp(A, B) = 2/4 = 0.50
    # conf(A => B) = 0.50 / 0.75 = 2/3 = 0.666666...
    # lift(A => B) = 0.50 / (0.75 * 0.75) = 0.50 / 0.5625 = 8/9 = 0.888888...
    supp, conf, lift = compute_rule_metrics({"A"}, {"B"}, transactions)
    assert pytest.approx(supp, 1e-5) == 0.50
    assert pytest.approx(conf, 1e-5) == 2.0 / 3.0
    assert pytest.approx(lift, 1e-5) == 8.0 / 9.0


def test_rule_metrics_disjoint_precondition():
    transactions = [{"A", "B"}]
    with pytest.raises(ValueError):
        # A and B share item 'A' -> must raise error
        compute_rule_metrics({"A"}, {"A", "B"}, transactions)


def test_rule_metrics_empty_precondition():
    transactions = [{"A", "B"}]
    with pytest.raises(ValueError):
        compute_rule_metrics(set(), {"B"}, transactions)
    with pytest.raises(ValueError):
        compute_rule_metrics({"A"}, set(), transactions)
