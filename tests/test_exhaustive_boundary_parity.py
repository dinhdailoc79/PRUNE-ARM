"""Independent exhaustive brute-force enumeration boundary parity tests.

Verifies exact rule tuples and integer counts (N, a, b, ab) between an unoptimized
power-set enumerator and the target-directed bitset engines across:
- empty required lists,
- conjunctive required_all (subset I_all <= A) vs disjunctive required_any (A & I_any != empty),
- conflicting required and forbidden sets (unsatisfiable -> empty G),
- excluded consequent (t in I_forbidden -> empty G),
- antecedent/total length caps,
- empty projected transactions preserving support denominator N = |D|.
"""
from __future__ import annotations

import itertools
import math
from typing import FrozenSet, List, Optional, Set, Tuple


RuleTuple = Tuple[Tuple[str, ...], str, int, int, int, int]


def brute_force_policy_rules(
    transactions: List[FrozenSet[str]],
    target: str,
    allowed: Set[str],
    req_all: Set[str],
    req_any: Set[str],
    forbidden: Set[str],
    cutoff: int,
    min_conf: float,
    min_lift: float,
    max_lhs: int,
    max_total_len: int = 4,
) -> List[RuleTuple]:
    n = len(transactions)  # Denominator N = |D| preserved regardless of projection
    if target in forbidden:
        return []
    universe = sorted({i for tx in transactions for i in tx} - {target})
    b = sum(1 for tx in transactions if target in tx)
    if b < cutoff or b == 0:
        return []
    eff_max_lhs = min(max_lhs, max_total_len - 1)
    out: List[RuleTuple] = []
    for k in range(1, eff_max_lhs + 1):
        for comb in itertools.combinations(universe, k):
            aset = set(comb)
            if not aset.issubset(allowed):
                continue
            if req_all and not req_all.issubset(aset):
                continue
            if req_any and not (aset & req_any):
                continue
            if (aset | {target}) & forbidden:
                continue
            a = sum(1 for tx in transactions if aset.issubset(tx))
            ab = sum(1 for tx in transactions if aset.issubset(tx) and target in tx)
            if ab < cutoff or a == 0:
                continue
            conf = ab / a
            lift = (ab * n) / (a * b)
            if conf >= min_conf and lift >= min_lift:
                out.append((tuple(sorted(comb)), target, n, a, b, ab))
    return sorted(out)


def push_bitset_rules(
    transactions: List[FrozenSet[str]],
    target: str,
    allowed: Set[str],
    req_all: Set[str],
    req_any: Set[str],
    forbidden: Set[str],
    cutoff: int,
    min_conf: float,
    min_lift: float,
    max_lhs: int,
    max_total_len: int = 4,
) -> List[RuleTuple]:
    n = len(transactions)
    if target in forbidden or (req_all & forbidden):
        return []
    eff_allowed = set(allowed) - set(forbidden) - {target}
    if not req_all.issubset(eff_allowed):
        return []
    if req_any and not (req_any & eff_allowed):
        return []
    selected = eff_allowed | {target}
    masks = {}
    for idx, tx in enumerate(transactions):
        bit = 1 << idx
        for item in tx:
            if item in selected:
                masks[item] = masks.get(item, 0) | bit
    t_mask = masks.get(target, 0)
    b = t_mask.bit_count()
    if b < cutoff:
        return []
    items = sorted(i for i in masks if i != target)
    eff_max_lhs = min(max_lhs, max_total_len - 1)
    out: List[RuleTuple] = []

    def visit(prefix: Tuple[str, ...], mask: int, start: int) -> None:
        for pos in range(start, len(items)):
            item = items[pos]
            cmask = mask & masks[item]
            ab = (cmask & t_mask).bit_count()
            if ab < cutoff:
                continue
            child = (*prefix, item)
            cset = set(child)
            a = cmask.bit_count()
            conf = ab / a
            lift = (ab * n) / (a * b)
            if (
                conf >= min_conf
                and lift >= min_lift
                and (not req_all or req_all.issubset(cset))
                and (not req_any or bool(cset & req_any))
            ):
                out.append((tuple(sorted(child)), target, n, a, b, ab))
            if len(child) < eff_max_lhs:
                visit(child, cmask, pos + 1)

    visit((), (1 << n) - 1, 0)
    return sorted(out)


FIXTURE_12 = [
    frozenset({"a", "b", "t"}),
    frozenset({"a", "b", "t"}),
    frozenset({"a", "b", "c", "t"}),
    frozenset({"a", "c", "t"}),
    frozenset({"b", "d", "t"}),
    frozenset({"a", "b"}),
    frozenset({"c", "u"}),
    frozenset({"u"}),          # Empty after projection onto {a,b,c,t}! Keeps N=12
    frozenset({"d"}),          # Empty after projection onto {a,b,c,t}! Keeps N=12
    frozenset({"u", "d"}),     # Empty after projection onto {a,b,c,t}! Keeps N=12
    frozenset({"a", "t"}),
    frozenset({"e"}),          # Empty after projection onto {a,b,c,t}! Keeps N=12
]


def test_required_all_vs_required_any_and_boundary_cutoff():
    # sigma = 0.25 -> ceil(0.25 * 12) = 3 (whereas dropping 4 empty projected rows would give ceil(0.25 * 8) = 2!)
    cutoff = math.ceil(0.25 * len(FIXTURE_12))
    assert cutoff == 3
    allowed = {"a", "b", "c"}

    # Conjunctive required_all={"a", "b"} -> only ({a, b} -> t) has ab=3 >= 3
    bf_all = brute_force_policy_rules(FIXTURE_12, "t", allowed, {"a", "b"}, set(), set(), cutoff, 0.5, 1.0, 3)
    ps_all = push_bitset_rules(FIXTURE_12, "t", allowed, {"a", "b"}, set(), set(), cutoff, 0.5, 1.0, 3)
    assert bf_all == ps_all
    assert len(ps_all) == 1 and ps_all[0] == (("a", "b"), "t", 12, 4, 6, 3)

    # Disjunctive required_any={"b", "c"} -> ({b} -> t) has ab=4, ({a, b} -> t) has ab=3; ({c} -> t) has ab=2 < 3 (boundary excluded!)
    bf_any = brute_force_policy_rules(FIXTURE_12, "t", allowed, set(), {"b", "c"}, set(), cutoff, 0.5, 1.0, 2)
    ps_any = push_bitset_rules(FIXTURE_12, "t", allowed, set(), {"b", "c"}, set(), cutoff, 0.5, 1.0, 2)
    assert bf_any == ps_any
    assert len(ps_any) == 2

    # Empty required lists
    bf_emp = brute_force_policy_rules(FIXTURE_12, "t", allowed, set(), set(), set(), cutoff, 0.5, 1.0, 3)
    ps_emp = push_bitset_rules(FIXTURE_12, "t", allowed, set(), set(), set(), cutoff, 0.5, 1.0, 3)
    assert bf_emp == ps_emp and len(ps_emp) == 3


def test_conflicts_and_excluded_consequent():
    cutoff = 2
    allowed = {"a", "b", "c"}
    # Conflict between required_all and forbidden -> empty
    assert brute_force_policy_rules(FIXTURE_12, "t", allowed, {"a"}, set(), {"a"}, cutoff, 0.1, 1.0, 3) == []
    assert push_bitset_rules(FIXTURE_12, "t", allowed, {"a"}, set(), {"a"}, cutoff, 0.1, 1.0, 3) == []
    # Excluded consequent -> empty
    assert brute_force_policy_rules(FIXTURE_12, "t", allowed, set(), set(), {"t"}, cutoff, 0.1, 1.0, 3) == []
    assert push_bitset_rules(FIXTURE_12, "t", allowed, set(), set(), {"t"}, cutoff, 0.1, 1.0, 3) == []
