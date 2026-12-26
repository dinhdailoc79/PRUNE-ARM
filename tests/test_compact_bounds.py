"""Unit tests for Compact 6-bound representation and counterexample verification (W2.0).

Tests:
- Single-program 6-bound propagation exactness vs brute-force completions
- Minimal counterexample demonstrating multi-program non-closure under 6 bounds
- Multi-program linear propagation across M independent 6-tuples
"""

import itertools
import pytest
from src.dsl.taxonomy import Taxonomy
from src.dsl.ast import Program
from src.dsl.snapshot import AssignmentStatus
from src.dsl.compact_bounds import (
    CompactBoundsPropagator,
    demonstrate_union_counterexample,
    Box6,
)


@pytest.fixture
def laminar_taxonomy():
    return Taxonomy.from_dict({
        "nodes": [
            {"id": "root", "parent": None, "is_leaf": False},
            {"id": "c1", "parent": "root", "is_leaf": False},
            {"id": "c2", "parent": "root", "is_leaf": False},
            {"id": "i1", "parent": "c1", "is_leaf": True},
            {"id": "i2", "parent": "c1", "is_leaf": True},
            {"id": "i3", "parent": "c2", "is_leaf": True},
            {"id": "i4", "parent": "c2", "is_leaf": True},
        ]
    })


def test_single_program_6_bound_exactness(laminar_taxonomy):
    """Verifies that 6-bound propagation perfectly agrees with brute-force feasibility."""
    prog = Program.from_dict({
        "program_id": "p_single",
        "atoms": [
            {"node_id": "c1", "scope": "antecedent", "lower": 1, "upper": 2},
            {"node_id": "c2", "scope": "consequent", "lower": 1, "upper": 2},
            {"node_id": "root", "scope": "union", "lower": 2, "upper": 3},
        ],
    })
    prog.validate_semantic(laminar_taxonomy, max_length=3)

    propagator = CompactBoundsPropagator(laminar_taxonomy, max_length=3)
    items = sorted(list(laminar_taxonomy.leaf_ids))

    # Test several prefixes
    prefixes = [
        {},  # empty prefix
        {"i1": AssignmentStatus.ANTECEDENT},
        {"i1": AssignmentStatus.ANTECEDENT, "i3": AssignmentStatus.CONSEQUENT},
        {"i1": AssignmentStatus.ABSENT, "i2": AssignmentStatus.ABSENT},  # Infeasible!
        {"i1": AssignmentStatus.ANTECEDENT, "i2": AssignmentStatus.ANTECEDENT, "i3": AssignmentStatus.CONSEQUENT, "i4": AssignmentStatus.CONSEQUENT},  # Length 4 > 3 -> Infeasible!
    ]

    for prefix in prefixes:
        full_assign = {i: prefix.get(i, AssignmentStatus.FREE) for i in items}

        # 6-bound propagator
        is_prop_feasible = propagator.evaluate_single_program(prog, full_assign)

        # Brute-force ground truth
        free_items = [i for i in items if full_assign[i] == AssignmentStatus.FREE]
        fixed_ante = {i for i in items if full_assign[i] == AssignmentStatus.ANTECEDENT}
        fixed_cons = {i for i in items if full_assign[i] == AssignmentStatus.CONSEQUENT}

        bf_feasible = False
        for choices in itertools.product(["ante", "cons", "absent"], repeat=len(free_items)):
            cand_a = set(fixed_ante)
            cand_c = set(fixed_cons)
            for item, ch in zip(free_items, choices):
                if ch == "ante":
                    cand_a.add(item)
                elif ch == "cons":
                    cand_c.add(item)

            if len(cand_a) >= 1 and len(cand_c) >= 1 and len(cand_a) + len(cand_c) <= 3:
                c1_ante = len(cand_a & {"i1", "i2"})
                c2_cons = len(cand_c & {"i3", "i4"})
                union_cnt = len(cand_a | cand_c)
                if 1 <= c1_ante <= 2 and 1 <= c2_cons <= 2 and 2 <= union_cnt <= 3:
                    bf_feasible = True
                    break

        assert is_prop_feasible == bf_feasible, f"Discrepancy on prefix {prefix}!"


def test_minimal_counterexample_multi_program_union():
    """Confirms Codex Review insight: Union of 2 programs is NOT a 6-bound set in ARM.

    Counterexample: P1={(3,1)}, P2={(1,3)} at root with L=4.
    Bounding box contains (2,2) which is a valid ARM point but violates both P1 and P2.
    """
    report = demonstrate_union_counterexample()

    assert report["program_1_points"] == {(3, 1)}
    assert report["program_2_points"] == {(1, 3)}
    assert report["true_union_points"] == {(3, 1), (1, 3)}
    assert (2, 2) in report["box_points"]
    assert report["spurious_false_positives"] == {(2, 2)}
    assert report["is_exact"] is False

    # Also verify production enumerator on this setup yields exactly 8 rules
    root_tax = Taxonomy.from_dict({
        "root_id": "root",
        "nodes": [
            {"id": "root", "parent": None, "is_leaf": False},
            *[{"id": i, "parent": "root", "is_leaf": True} for i in "abcd"],
        ],
    })
    ps = [
        Program.from_dict({
            "program_id": "p1",
            "atoms": [
                {"scope": "antecedent", "node_id": "root", "lower": 3, "upper": 3},
                {"scope": "consequent", "node_id": "root", "lower": 1, "upper": 1},
            ],
        }),
        Program.from_dict({
            "program_id": "p2",
            "atoms": [
                {"scope": "antecedent", "node_id": "root", "lower": 1, "upper": 1},
                {"scope": "consequent", "node_id": "root", "lower": 3, "upper": 3},
            ],
        }),
    ]
    for p in ps:
        p.validate_semantic(root_tax, max_length=4)

    from src.dsl.enumerator import ExhaustiveEnumerator
    enum = ExhaustiveEnumerator(list("abcd"), [set("abcd")], max_length=4, min_support=0.1, min_confidence=0.1)
    rules, _ = enum.evaluate_union(ps, root_tax)
    assert len(rules) == 8
    actual_pairs = sorted({(len(r.antecedent), len(r.consequent)) for r in rules})
    assert actual_pairs == [(1, 3), (3, 1)]


def test_m_independent_6_bound_propagators_exact_union(laminar_taxonomy):
    """Shows that M independent 6-bound propagators solve union feasibility in O(M*|T|)

    without spurious false positives.
    """
    p1 = Program.from_dict({
        "program_id": "p1",
        "atoms": [{"node_id": "c1", "scope": "antecedent", "lower": 2, "upper": 2}],
    })
    p1.validate_semantic(laminar_taxonomy, max_length=4)

    p2 = Program.from_dict({
        "program_id": "p2",
        "atoms": [{"node_id": "c2", "scope": "consequent", "lower": 2, "upper": 2}],
    })
    p2.validate_semantic(laminar_taxonomy, max_length=4)

    propagator = CompactBoundsPropagator(laminar_taxonomy, max_length=4)

    # Prefix: i1 absent -> p1 infeasible, p2 still feasible
    assign = {"i1": AssignmentStatus.ABSENT, "i2": AssignmentStatus.FREE, "i3": AssignmentStatus.FREE, "i4": AssignmentStatus.FREE}
    assert propagator.evaluate_union([p1, p2], assign) is True

    # Prefix: both i1 and i3 absent -> both infeasible
    assign_both_dead = {"i1": AssignmentStatus.ABSENT, "i2": AssignmentStatus.FREE, "i3": AssignmentStatus.ABSENT, "i4": AssignmentStatus.FREE}
    assert propagator.evaluate_union([p1, p2], assign_both_dead) is False


def test_constraint_subtree_signature_and_sharing_metrics(laminar_taxonomy):
    """Verifies that constraint subtree signatures and sharing ratio K/(M|T|) work correctly."""
    from src.dsl.compact_bounds import (
        get_constraint_subtree_signature,
        compute_sharing_metrics,
    )

    p1 = Program.from_dict({
        "program_id": "p1",
        "atoms": [{"node_id": "c1", "scope": "antecedent", "lower": 1, "upper": 2}],
    })
    p1.validate_semantic(laminar_taxonomy, max_length=3)

    # Identical structure in p2
    p2 = Program.from_dict({
        "program_id": "p2",
        "atoms": [{"node_id": "c1", "scope": "antecedent", "lower": 1, "upper": 2}],
    })
    p2.validate_semantic(laminar_taxonomy, max_length=3)

    # Different structure in p3
    p3 = Program.from_dict({
        "program_id": "p3",
        "atoms": [{"node_id": "c2", "scope": "consequent", "lower": 1, "upper": 2}],
    })
    p3.validate_semantic(laminar_taxonomy, max_length=3)

    # Test identical programs sharing
    metrics_identical = compute_sharing_metrics([p1, p2], laminar_taxonomy, max_length=3)
    assert metrics_identical["M"] == 2
    assert metrics_identical["tree_size"] == 7
    assert metrics_identical["total_subproblems"] == 14
    # Because p1 and p2 are structurally identical, K should be exactly 7
    assert metrics_identical["distinct_signatures_K"] == 7
    assert metrics_identical["sharing_ratio"] == 0.5
    assert metrics_identical["reuse_potential"] == 0.5

    # Test diagnostic evaluation
    propagator = CompactBoundsPropagator(laminar_taxonomy, max_length=3)
    assign = {"i1": AssignmentStatus.FREE, "i2": AssignmentStatus.FREE, "i3": AssignmentStatus.FREE, "i4": AssignmentStatus.FREE}
    is_feas, cands_eval, t_ms = propagator.evaluate_union_diagnostic([p1, p2], assign, early_stop=True)
    assert is_feas is True
    assert cands_eval == 1  # Stopped at first candidate!
    assert t_ms >= 0.0


def test_candidate_deduplication_and_dominance_reduction(laminar_taxonomy):
    """Verifies candidate deduplication and interval dominance pruning (R3).

    Specifically tests:
    - Identical programs are deduplicated (M_raw -> M_unique)
    - Contained intervals (e.g. [1, 2] vs [1, 3]) are dominance-eliminated (M_unique -> M_after_dominance)
    - Incomparable programs are preserved.
    """
    from src.dsl.compact_bounds import reduce_candidate_programs

    # 4 programs:
    # p1: c1 in [1, 2]
    # p2: c1 in [1, 2] (duplicate of p1)
    # p3: c1 in [1, 3] (dominates p1 and p2 because [1, 2] is a subset of [1, 3])
    # p4: c2 in [1, 2] (incomparable, preserved)
    p1 = Program.from_dict({
        "program_id": "p1",
        "atoms": [{"node_id": "c1", "scope": "antecedent", "lower": 1, "upper": 2}],
    })
    p1.validate_semantic(laminar_taxonomy, max_length=3)

    p2 = Program.from_dict({
        "program_id": "p2",
        "atoms": [{"node_id": "c1", "scope": "antecedent", "lower": 1, "upper": 2}],
    })
    p2.validate_semantic(laminar_taxonomy, max_length=3)

    p3 = Program.from_dict({
        "program_id": "p3",
        "atoms": [{"node_id": "c1", "scope": "antecedent", "lower": 1, "upper": 3}],
    })
    p3.validate_semantic(laminar_taxonomy, max_length=3)

    p4 = Program.from_dict({
        "program_id": "p4",
        "atoms": [{"node_id": "c2", "scope": "consequent", "lower": 1, "upper": 2}],
    })
    p4.validate_semantic(laminar_taxonomy, max_length=3)

    pruned, meta = reduce_candidate_programs([p1, p2, p3, p4], laminar_taxonomy, max_length=3)

    assert meta["M_raw"] == 4
    assert meta["M_unique"] == 3  # p1/p2 merged
    assert meta["M_after_dominance"] == 2  # p3 dominates p1, p4 preserved
    assert meta["duplicates_removed"] == 1
    assert meta["dominated_removed"] == 1

    pruned_ids = [p.program_id for p in pruned]
    assert "p3" in pruned_ids
    assert "p4" in pruned_ids
    assert "p1" not in pruned_ids


def test_union_sharing_diagnostic_evaluation(laminar_taxonomy):
    """Verifies dynamic sharing diagnostic tracking subtree visits and unique signatures per query."""
    from src.dsl.compact_bounds import (
        CompactBoundsPropagator,
        evaluate_union_sharing_diagnostic,
    )

    p1 = Program.from_dict({
        "program_id": "p1",
        "atoms": [{"node_id": "c1", "scope": "antecedent", "lower": 1, "upper": 2}],
    })
    p1.validate_semantic(laminar_taxonomy, max_length=3)

    p2 = Program.from_dict({
        "program_id": "p2",
        "atoms": [{"node_id": "c2", "scope": "consequent", "lower": 1, "upper": 2}],
    })
    p2.validate_semantic(laminar_taxonomy, max_length=3)

    propagator = CompactBoundsPropagator(laminar_taxonomy, max_length=3)
    assign = {"i1": AssignmentStatus.FREE, "i2": AssignmentStatus.FREE, "i3": AssignmentStatus.FREE, "i4": AssignmentStatus.FREE}

    diag = evaluate_union_sharing_diagnostic(propagator, [p1, p2], assign, early_stop=True)
    assert diag["is_feasible"] is True
    assert diag["candidates_evaluated"] == 1  # early exit on first SAT candidate
    assert diag["raw_subtree_visits"] == len(laminar_taxonomy.nodes)
    assert diag["unique_subtree_visits"] == len(laminar_taxonomy.nodes)


def test_four_leaf_diagnostic_counterexample():
    """Verifies the 4-leaf counterexample from Codex Review F1:
    Taxonomy: root with 4 leaves (i0..i3). L=3.
    P1: count(A, root) = 2
    P2: count(A, root) = 1
    Assignment: i0=ANTECEDENT, i1=CONSEQUENT, i2=ABSENT, i3=ABSENT.
    Expected: 10 visits, 6 unique signatures (4 leaves shared + 2 root distinct), 40% reuse.
    """
    from src.dsl.compact_bounds import (
        CompactBoundsPropagator,
        evaluate_union_sharing_diagnostic,
    )

    tax = Taxonomy.from_dict({
        "nodes": [{"id": "root", "parent": None, "is_leaf": False}]
        + [{"id": f"i{i}", "parent": "root", "is_leaf": True} for i in range(4)]
    })
    programs = []
    for count in [2, 1]:
        p = Program.from_dict({
            "program_id": f"a{count}",
            "atoms": [{"node_id": "root", "scope": "antecedent", "lower": count, "upper": count}],
        })
        p.validate_semantic(tax, max_length=3)
        programs.append(p)

    assign = {
        "i0": AssignmentStatus.ANTECEDENT,
        "i1": AssignmentStatus.CONSEQUENT,
        "i2": AssignmentStatus.ABSENT,
        "i3": AssignmentStatus.ABSENT,
    }
    prop = CompactBoundsPropagator(tax, 3)

    diag = evaluate_union_sharing_diagnostic(prop, programs, assign)
    assert diag["is_feasible"] is True
    assert diag["candidates_evaluated"] == 2
    assert diag["raw_subtree_visits"] == 10
    assert diag["unique_subtree_visits"] == 6
    assert round(diag["reuse_potential"], 4) == 0.4


def test_cached_vs_uncached_diagnostic_oracle_and_order_invariance(laminar_taxonomy):
    """Oracle comparison: cached vs uncached diagnostic signatures on prefixes with
    multi-program early exit (before and after reduction), plus order invariance.
    """
    from unittest.mock import patch
    import src.dsl.compact_bounds as cb
    from src.dsl.compact_bounds import (
        CompactBoundsPropagator,
        evaluate_union_sharing_diagnostic,
        reduce_candidate_programs,
        get_constraint_subtree_signature,
    )

    orig_sig = get_constraint_subtree_signature

    def uncached_sig(node_id, prog, tax, max_len, _cache=None):
        return orig_sig(node_id, prog, tax, max_len, _cache=None)

    # Build 3 programs: p1 (demanding), p2 (moderate), p3 (consequent focus)
    p1 = Program.from_dict({
        "program_id": "p1",
        "atoms": [{"node_id": "c1", "scope": "antecedent", "lower": 2, "upper": 2}],
    })
    p1.validate_semantic(laminar_taxonomy, max_length=3)

    p2 = Program.from_dict({
        "program_id": "p2",
        "atoms": [{"node_id": "c1", "scope": "antecedent", "lower": 1, "upper": 2}],
    })
    p2.validate_semantic(laminar_taxonomy, max_length=3)

    p3 = Program.from_dict({
        "program_id": "p3",
        "atoms": [{"node_id": "c2", "scope": "consequent", "lower": 1, "upper": 1}],
    })
    p3.validate_semantic(laminar_taxonomy, max_length=3)

    programs = [p1, p2, p3]
    pruned, _ = reduce_candidate_programs(programs, laminar_taxonomy, max_length=3)
    prop = CompactBoundsPropagator(laminar_taxonomy, max_length=3)

    test_assignments = [
        {"i1": AssignmentStatus.ANTECEDENT, "i2": AssignmentStatus.FREE},
        {"i1": AssignmentStatus.ANTECEDENT, "i2": AssignmentStatus.ABSENT},
        {"i1": AssignmentStatus.CONSEQUENT, "i2": AssignmentStatus.CONSEQUENT},
    ]

    for assign in test_assignments:
        diag_cached = evaluate_union_sharing_diagnostic(prop, programs, assign, early_stop=True)
        with patch.object(cb, "get_constraint_subtree_signature", uncached_sig):
            diag_uncached = evaluate_union_sharing_diagnostic(prop, programs, assign, early_stop=True)
        assert diag_cached["is_feasible"] == diag_uncached["is_feasible"]
        assert diag_cached["raw_subtree_visits"] == diag_uncached["raw_subtree_visits"]
        assert diag_cached["unique_subtree_visits"] == diag_uncached["unique_subtree_visits"]

        diag_pruned_cached = evaluate_union_sharing_diagnostic(prop, pruned, assign, early_stop=True)
        with patch.object(cb, "get_constraint_subtree_signature", uncached_sig):
            diag_pruned_uncached = evaluate_union_sharing_diagnostic(prop, pruned, assign, early_stop=True)
        assert diag_pruned_cached["is_feasible"] == diag_pruned_uncached["is_feasible"]
        assert diag_pruned_cached["raw_subtree_visits"] == diag_pruned_uncached["raw_subtree_visits"]
        assert diag_pruned_cached["unique_subtree_visits"] == diag_pruned_uncached["unique_subtree_visits"]

    # Invariance under program order when visit sets match (both UNSAT)
    all_unsat_assign = {
        "i1": AssignmentStatus.ABSENT,
        "i2": AssignmentStatus.ABSENT,
        "i3": AssignmentStatus.ABSENT,
        "i4": AssignmentStatus.ABSENT,
    }
    diag_fwd = evaluate_union_sharing_diagnostic(prop, [p1, p2], all_unsat_assign, early_stop=True)
    diag_rev = evaluate_union_sharing_diagnostic(prop, [p2, p1], all_unsat_assign, early_stop=True)
    assert diag_fwd["is_feasible"] == diag_rev["is_feasible"] is False
    assert diag_fwd["raw_subtree_visits"] == diag_rev["raw_subtree_visits"]
    assert diag_fwd["unique_subtree_visits"] == diag_rev["unique_subtree_visits"]

