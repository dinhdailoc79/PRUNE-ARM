"""
Completely independent, raw reference verifier for association rule constraints.
Part of Work Order W1 (II.12 RAG Constraint Mining) — Revision 1.

CRITICAL DESIGN PRINCIPLE:
- Strictly does NOT import or use src.dsl.interpreter, src.dsl.ast, or src.dsl.metrics.
- Uses independent primitive set algebra and raw dictionary access.
- Serves as the independent ground truth to verify the production interpreter.
"""

from typing import Set, List, Dict, Tuple, Any
from itertools import combinations


def raw_compute_support(itemset: Set[str], raw_transactions: List[Set[str]]) -> float:
    """Independent brute-force support counting."""
    if not raw_transactions:
        return 0.0
    if not itemset:
        return 1.0
    c = 0
    for t in raw_transactions:
        if itemset.issubset(t):
            c += 1
    return c / len(raw_transactions)


def raw_compute_rule_metrics(
    A: Set[str], 
    B: Set[str], 
    raw_transactions: List[Set[str]]
) -> Tuple[float, float, float]:
    """Independent brute-force rule metric computation."""
    if not raw_transactions or not A or not B:
        return 0.0, 0.0, 0.0
    n = len(raw_transactions)
    union_set = A | B
    cnt_A = sum(1 for t in raw_transactions if A.issubset(t))
    cnt_B = sum(1 for t in raw_transactions if B.issubset(t))
    cnt_union = sum(1 for t in raw_transactions if union_set.issubset(t))
    
    supp_union = cnt_union / n
    supp_A = cnt_A / n
    supp_B = cnt_B / n
    
    conf = (supp_union / supp_A) if supp_A > 0 else 0.0
    lift = (supp_union / (supp_A * supp_B)) if (supp_A > 0 and supp_B > 0) else 0.0
    return supp_union, conf, lift


def raw_generate_rules(
    items: List[str],
    raw_transactions: List[Set[str]],
    max_length: int,
    min_support: float,
    min_confidence: float
) -> List[Tuple[Tuple[str, ...], Tuple[str, ...], float, float]]:
    """
    Independent brute-force rule generation for universe U(D, theta).
    Returns list of (tuple(A), tuple(B), support, confidence).
    """
    rules = []
    sorted_items = sorted(list(set(items)))
    n_items = len(sorted_items)
    
    for k in range(2, min(max_length, n_items) + 1):
        for combo in combinations(sorted_items, k):
            combo_set = set(combo)
            for len_A in range(1, k):
                for A_tuple in combinations(combo, len_A):
                    A_set = set(A_tuple)
                    B_set = combo_set - A_set
                    supp, conf, _ = raw_compute_rule_metrics(A_set, B_set, raw_transactions)
                    if supp >= min_support and conf >= min_confidence:
                        rules.append((tuple(sorted(A_set)), tuple(sorted(B_set)), supp, conf))
    return rules


def raw_verify_atom(
    atom_dict: Dict[str, Any],
    A: Set[str],
    B: Set[str],
    raw_leaves_map: Dict[str, Set[str]]
) -> bool:
    """Independent atom verification."""
    scope = atom_dict["scope"]
    if scope == "antecedent":
        target = A
    elif scope == "consequent":
        target = B
    elif scope == "union":
        target = A | B
    else:
        return False
        
    node_id = atom_dict["node_id"]
    if node_id not in raw_leaves_map:
        return False
        
    leaves = raw_leaves_map[node_id]
    matched_count = len(target.intersection(leaves))
    return atom_dict["lower"] <= matched_count <= atom_dict["upper"]


def raw_verify_program(
    program_dict: Dict[str, Any],
    A: Set[str],
    B: Set[str],
    raw_leaves_map: Dict[str, Set[str]]
) -> bool:
    """Independent program verification (conjunction of atoms)."""
    if program_dict.get("status") != "valid":
        return False
    atoms = program_dict.get("atoms", [])
    if not atoms or len(atoms) == 0:
        return False
    for a in atoms:
        if not raw_verify_atom(a, A, B, raw_leaves_map):
            return False
    return True


def raw_verify_union(
    program_dicts: List[Dict[str, Any]],
    A: Set[str],
    B: Set[str],
    raw_leaves_map: Dict[str, Set[str]]
) -> Tuple[bool, int]:
    """Independent multi-candidate union verification (disjunction)."""
    bitmask = 0
    for j, p in enumerate(program_dicts):
        if raw_verify_program(p, A, B, raw_leaves_map):
            bitmask |= (1 << j)
    return (bitmask > 0), bitmask
