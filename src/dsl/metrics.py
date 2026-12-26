"""
Exact calculation of association rule metrics (Support, Confidence, Lift)
and benchmark quality metrics (Recall, Precision, Union Fraction, Excess Ratio).
Part of Work Order W1 (II.12 RAG Constraint Mining) — Revision 1.

Strictly follows Section 1 of 02_EXPERIMENT_PROTOCOL.md and spec/semantics.md.
"""

from typing import Set, List, Tuple, Optional, Any


def compute_itemset_support(itemset: Set[str], transactions: List[Set[str]]) -> float:
    """
    Computes exact support for an itemset:
    supp(X) = count(t in D : X <= t) / |D|
    """
    if not transactions:
        return 0.0
    if not itemset:
        return 1.0
        
    count = sum(1 for t in transactions if itemset.issubset(t))
    return count / len(transactions)


def compute_rule_metrics(
    A: Set[str], 
    B: Set[str], 
    transactions: List[Set[str]]
) -> Tuple[float, float, float]:
    """
    Computes exact (support, confidence, lift) for rule r = (A, B).
    
    Invariants:
    - A and B must be non-empty and disjoint.
    - If supp(A) == 0, confidence and lift are 0.0.
    - If supp(B) == 0, lift is 0.0.
    """
    if not transactions:
        return 0.0, 0.0, 0.0
    if not A or not B:
        raise ValueError("Antecedent A and Consequent B must be non-empty")
    if not A.isdisjoint(B):
        raise ValueError("Antecedent A and Consequent B must be disjoint")

    n_trans = len(transactions)
    union_set = A | B

    count_A = 0
    count_B = 0
    count_union = 0

    for t in transactions:
        has_A = A.issubset(t)
        has_B = B.issubset(t)
        
        if has_A:
            count_A += 1
        if has_B:
            count_B += 1
        if has_A and has_B:
            count_union += 1

    supp_union = count_union / n_trans
    supp_A = count_A / n_trans
    supp_B = count_B / n_trans

    # Confidence: supp(A union B) / supp(A)
    confidence = (supp_union / supp_A) if supp_A > 0 else 0.0

    # Lift: supp(A union B) / (supp(A) * supp(B))
    lift = (supp_union / (supp_A * supp_B)) if (supp_A > 0 and supp_B > 0) else 0.0

    return supp_union, confidence, lift


def compute_formal_recall(discovered_rules: Set[Any], gold_rules: Set[Any]) -> Optional[float]:
    """
    Formal Recall: |G intersection O| / |G|.
    If G is empty: returns None (NA) - NEVER returns 1.0 or 100%!
    """
    if not gold_rules or len(gold_rules) == 0:
        return None
    return len(discovered_rules & gold_rules) / len(gold_rules)


def compute_formal_precision(discovered_rules: Set[Any], gold_rules: Set[Any]) -> Optional[float]:
    """
    Formal Precision: |G intersection O| / |O|.
    If O is empty: returns None (NA).
    """
    if not discovered_rules or len(discovered_rules) == 0:
        return None
    return len(discovered_rules & gold_rules) / len(discovered_rules)


def compute_union_fraction(discovered_rules: Set[Any], universe_rules: Set[Any]) -> float:
    """
    Union Fraction: |O| / |U(D, theta)|.
    Denominator is strictly the complete reference universe U.
    """
    if not universe_rules or len(universe_rules) == 0:
        return 0.0
    return len(discovered_rules) / len(universe_rules)


def compute_excess_ratio(discovered_rules: Set[Any], gold_rules: Set[Any]) -> float:
    """
    Excess Ratio: |O \\ G| / max(1, |G|).
    """
    g_len = len(gold_rules) if gold_rules else 0
    excess_count = len(discovered_rules - gold_rules) if gold_rules else len(discovered_rules)
    return excess_count / max(1, g_len)
