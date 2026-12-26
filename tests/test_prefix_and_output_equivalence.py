"""Unified verification harness for A0 (brute force), A5 (CP-SAT), and Compact 6-bounds (W2.0_rev1).

Tests:
1. Exhaustive 256 partial assignments (4^4) on a 4-leaf taxonomy fixture,
   cross-verifying A5 CP-SAT, Compact 6-bounds, and Brute Force on the exact same prefix.
2. 1,000 seeded generated problem/prefix instances (n <= 8, deep/skewed trees,
   leaf/internal/root atoms, lower==upper, conflicting atoms, multi-candidate),
   verifying zero false prunes and exact feasibility agreement.
3. Complete rule output equivalence across 3 dedicated fixtures,
   comparing A0, A5, and W1 ExhaustiveEnumerator on rule sets, support, confidence, and lift.
4. Mutation sensitivity in tree search pruner.
"""

import time
import random
import itertools
import pytest
from typing import Set, Dict, List, Tuple
from src.dsl.taxonomy import Taxonomy
from src.dsl.ast import Program, ProgramStatus
from src.dsl.snapshot import AssignmentStatus
from src.dsl.cpsat_solver import CPSATSolver, SolverStatus
from src.dsl.compact_bounds import CompactBoundsPropagator
from src.dsl.tree_search_runner import TreeSearchRunner
from src.dsl.enumerator import ExhaustiveEnumerator


# --- Fixtures ---

def build_test_setup_fixture_1():
    """Fixture 1: Cross-department constraints (produces exactly 28 rules)."""
    taxonomy = Taxonomy.from_dict({
        "nodes": [
            {"id": "root", "parent": None, "is_leaf": False},
            {"id": "dept_1", "parent": "root", "is_leaf": False},
            {"id": "dept_2", "parent": "root", "is_leaf": False},
            {"id": "item_a", "parent": "dept_1", "is_leaf": True},
            {"id": "item_b", "parent": "dept_1", "is_leaf": True},
            {"id": "item_c", "parent": "dept_2", "is_leaf": True},
            {"id": "item_d", "parent": "dept_2", "is_leaf": True},
        ]
    })
    transactions = [
        {"item_a", "item_c"},
        {"item_a", "item_b", "item_c"},
        {"item_a", "item_c", "item_d"},
        {"item_b", "item_c", "item_d"},
        {"item_a", "item_b", "item_c", "item_d"},
    ]
    p1 = Program.from_dict({
        "program_id": "p1_cross_dept",
        "atoms": [
            {"node_id": "dept_1", "scope": "antecedent", "lower": 1, "upper": 2},
            {"node_id": "dept_2", "scope": "consequent", "lower": 1, "upper": 2},
        ],
    })
    p1.validate_semantic(taxonomy, max_length=3)

    p2 = Program.from_dict({
        "program_id": "p2_union_bound",
        "atoms": [
            {"node_id": "root", "scope": "union", "lower": 2, "upper": 3},
            {"node_id": "dept_2", "scope": "antecedent", "lower": 1, "upper": 2},
        ],
    })
    p2.validate_semantic(taxonomy, max_length=3)
    return taxonomy, [p1, p2], transactions


def build_test_setup_fixture_2():
    """Fixture 2: Single item specific demand and cardinality bound."""
    taxonomy = Taxonomy.from_dict({
        "nodes": [
            {"id": "root", "parent": None, "is_leaf": False},
            {"id": "food", "parent": "root", "is_leaf": False},
            {"id": "apple", "parent": "food", "is_leaf": True},
            {"id": "banana", "parent": "food", "is_leaf": True},
            {"id": "milk", "parent": "root", "is_leaf": True},
        ]
    })
    transactions = [
        {"apple", "banana", "milk"},
        {"apple", "milk"},
        {"banana", "milk"},
        {"apple", "banana"},
    ]
    p = Program.from_dict({
        "program_id": "p_food_milk",
        "atoms": [
            {"node_id": "food", "scope": "antecedent", "lower": 1, "upper": 2},
            {"node_id": "milk", "scope": "consequent", "lower": 1, "upper": 1},
        ],
    })
    p.validate_semantic(taxonomy, max_length=3)
    return taxonomy, [p], transactions


def build_test_setup_fixture_3():
    """Fixture 3: Disjoint conflicting candidate programs in union."""
    taxonomy = Taxonomy.from_dict({
        "nodes": [
            {"id": "root", "parent": None, "is_leaf": False},
            {"id": "x1", "parent": "root", "is_leaf": True},
            {"id": "x2", "parent": "root", "is_leaf": True},
            {"id": "x3", "parent": "root", "is_leaf": True},
        ]
    })
    transactions = [
        {"x1", "x2"},
        {"x2", "x3"},
        {"x1", "x3"},
        {"x1", "x2", "x3"},
    ]
    p1 = Program.from_dict({
        "program_id": "p_x1_ante",
        "atoms": [{"node_id": "x1", "scope": "antecedent", "lower": 1, "upper": 1}],
    })
    p1.validate_semantic(taxonomy, max_length=3)
    p2 = Program.from_dict({
        "program_id": "p_x3_cons",
        "atoms": [{"node_id": "x3", "scope": "consequent", "lower": 1, "upper": 1}],
    })
    p2.validate_semantic(taxonomy, max_length=3)
    return taxonomy, [p1, p2], transactions


# --- Test 1: Exhaustive 256 Partial Assignments ---

def test_exhaustive_256_partial_assignments_cross_check():
    """Codex F2 requirement: Evaluate ALL 4^4 = 256 partial assignments on 4 leaves.

    Cross-verifies Brute Force ground truth, CP-SAT (A5), and Compact 6-bounds.
    """
    taxonomy, programs, _ = build_test_setup_fixture_1()
    p1 = programs[0]
    solver = CPSATSolver(taxonomy, max_length=3)
    propagator = CompactBoundsPropagator(taxonomy, max_length=3)
    items = sorted(list(taxonomy.leaf_ids))

    statuses = [
        AssignmentStatus.FREE,
        AssignmentStatus.ANTECEDENT,
        AssignmentStatus.CONSEQUENT,
        AssignmentStatus.ABSENT,
    ]

    total_assignments_checked = 0
    mismatches = 0

    for assign_tuple in itertools.product(statuses, repeat=4):
        assignment = dict(zip(items, assign_tuple))
        total_assignments_checked += 1

        # Independent Brute Force Completion
        free_items = [i for i in items if assignment[i] == AssignmentStatus.FREE]
        fixed_ante = {i for i in items if assignment[i] == AssignmentStatus.ANTECEDENT}
        fixed_cons = {i for i in items if assignment[i] == AssignmentStatus.CONSEQUENT}

        bf_has_completion = False
        for choices in itertools.product(["ante", "cons", "absent"], repeat=len(free_items)):
            cand_a = set(fixed_ante)
            cand_c = set(fixed_cons)
            for it, ch in zip(free_items, choices):
                if ch == "ante":
                    cand_a.add(it)
                elif ch == "cons":
                    cand_c.add(it)

            if len(cand_a) >= 1 and len(cand_c) >= 1 and len(cand_a) + len(cand_c) <= 3:
                dept_1_leaves = set(taxonomy.nodes["dept_1"].descendant_leaves)
                dept_2_leaves = set(taxonomy.nodes["dept_2"].descendant_leaves)
                c1 = len(cand_a & dept_1_leaves)
                c2 = len(cand_c & dept_2_leaves)
                if 1 <= c1 <= 2 and 1 <= c2 <= 2:
                    bf_has_completion = True
                    break

        # CP-SAT Solver
        solver_res = solver.check_program_feasibility(p1, assignment)
        cpsat_ok = (solver_res.status == SolverStatus.FEASIBLE)

        # Compact 6-bounds
        prop_ok = propagator.evaluate_single_program(p1, assignment)

        if cpsat_ok != bf_has_completion or prop_ok != bf_has_completion:
            mismatches += 1

    assert total_assignments_checked == 256, f"Expected exactly 256 assignments, got {total_assignments_checked}"
    assert mismatches == 0, f"Discrepancies found across 256 assignments: {mismatches}"


# --- Test 2: 1,000 Seeded Problem / Prefix Instances ---

def test_1000_generated_problem_prefix_instances():
    """Codex F2 requirement: 1,000 seeded generated problem/prefix pairs.

    Covers balanced/deep/skewed trees, leaf/internal/root atoms, lower==upper,
    conflicting atoms, and 1-3 candidate programs.
    """
    random.seed(42)

    taxonomies = [
        # Balanced 4-leaf
        Taxonomy.from_dict({
            "nodes": [
                {"id": "root", "parent": None, "is_leaf": False},
                {"id": "c1", "parent": "root", "is_leaf": False},
                {"id": "c2", "parent": "root", "is_leaf": False},
                {"id": "i1", "parent": "c1", "is_leaf": True},
                {"id": "i2", "parent": "c1", "is_leaf": True},
                {"id": "i3", "parent": "c2", "is_leaf": True},
                {"id": "i4", "parent": "c2", "is_leaf": True},
            ]
        }),
        # Deep skewed 5-leaf chain
        Taxonomy.from_dict({
            "nodes": [
                {"id": "root", "parent": None, "is_leaf": False},
                {"id": "branch_a", "parent": "root", "is_leaf": False},
                {"id": "sub_a1", "parent": "branch_a", "is_leaf": False},
                {"id": "leaf_1", "parent": "sub_a1", "is_leaf": True},
                {"id": "leaf_2", "parent": "sub_a1", "is_leaf": True},
                {"id": "leaf_3", "parent": "branch_a", "is_leaf": True},
                {"id": "branch_b", "parent": "root", "is_leaf": False},
                {"id": "leaf_4", "parent": "branch_b", "is_leaf": True},
                {"id": "leaf_5", "parent": "branch_b", "is_leaf": True},
            ]
        }),
        # 6-leaf tree with 3 branches
        Taxonomy.from_dict({
            "nodes": [
                {"id": "root", "parent": None, "is_leaf": False},
                {"id": "g1", "parent": "root", "is_leaf": False},
                {"id": "g2", "parent": "root", "is_leaf": False},
                {"id": "g3", "parent": "root", "is_leaf": False},
                {"id": "k1", "parent": "g1", "is_leaf": True},
                {"id": "k2", "parent": "g1", "is_leaf": True},
                {"id": "k3", "parent": "g2", "is_leaf": True},
                {"id": "k4", "parent": "g2", "is_leaf": True},
                {"id": "k5", "parent": "g3", "is_leaf": True},
                {"id": "k6", "parent": "g3", "is_leaf": True},
            ]
        }),
    ]

    total_cases = 0
    discrepancies = 0

    for trial in range(1000):
        tax = random.choice(taxonomies)
        leaf_ids = sorted(list(tax.leaf_ids))
        all_node_ids = list(tax.nodes.keys())
        max_len = random.choice([3, 4])

        num_progs = random.randint(1, 3)
        programs = []
        for p_idx in range(num_progs):
            num_atoms = random.randint(1, 3)
            atoms = []
            for _ in range(num_atoms):
                target_node = random.choice(all_node_ids)
                scope = random.choice(["antecedent", "consequent", "union"])
                target_leaves = len(tax.nodes[target_node].descendant_leaves)
                low = random.randint(0, min(target_leaves, max_len))
                r_type = random.random()
                if r_type < 0.1:
                    high = low - 1  # unsatisfiable
                elif r_type < 0.4:
                    high = low  # exact bound (lower == upper)
                else:
                    high = random.randint(low, min(target_leaves, max_len))
                atoms.append({"node_id": target_node, "scope": scope, "lower": low, "upper": high})
            p = Program.from_dict({"program_id": f"p_{trial}_{p_idx}", "atoms": atoms})
            p.validate_semantic(tax, max_length=max_len)
            programs.append(p)

        # Random partial prefix assignment
        assignment = {}
        for item in leaf_ids:
            r = random.random()
            if r < 0.35:
                assignment[item] = AssignmentStatus.FREE
            elif r < 0.55:
                assignment[item] = AssignmentStatus.ANTECEDENT
            elif r < 0.75:
                assignment[item] = AssignmentStatus.CONSEQUENT
            else:
                assignment[item] = AssignmentStatus.ABSENT

        # Independent Brute Force Ground Truth across valid programs in union
        free_items = [i for i in leaf_ids if assignment[i] == AssignmentStatus.FREE]
        fixed_ante = {i for i in leaf_ids if assignment[i] == AssignmentStatus.ANTECEDENT}
        fixed_cons = {i for i in leaf_ids if assignment[i] == AssignmentStatus.CONSEQUENT}
        valid_programs = [p for p in programs if p.status == ProgramStatus.VALID]

        bf_union_feasible = False
        if valid_programs:
            for ch in itertools.product(["ante", "cons", "absent"], repeat=len(free_items)):
                ca = set(fixed_ante)
                cc = set(fixed_cons)
                for it, c in zip(free_items, ch):
                    if c == "ante":
                        ca.add(it)
                    elif c == "cons":
                        cc.add(it)
                if len(ca) >= 1 and len(cc) >= 1 and len(ca) + len(cc) <= max_len:
                    for prog in valid_programs:
                        prog_sat = True
                        for atom in prog.atoms:
                            target_leaves = tax.nodes[atom.node_id].descendant_leaves
                            if atom.scope.value == "antecedent":
                                cnt = len(ca & target_leaves)
                            elif atom.scope.value == "consequent":
                                cnt = len(cc & target_leaves)
                            else:
                                cnt = len((ca | cc) & target_leaves)
                            if not (atom.lower <= cnt <= atom.upper):
                                prog_sat = False
                                break
                        if prog_sat:
                            bf_union_feasible = True
                            break
                if bf_union_feasible:
                    break

        # CP-SAT Solver
        solver = CPSATSolver(tax, max_length=max_len)
        cpsat_feasible, _ = solver.check_union_feasibility(programs, assignment)

        # Compact 6-bounds Propagator
        propagator = CompactBoundsPropagator(tax, max_length=max_len)
        prop_feasible = propagator.evaluate_union(valid_programs, assignment)

        if cpsat_feasible != bf_union_feasible:
            discrepancies += 1
        if prop_feasible != bf_union_feasible:
            discrepancies += 1

        total_cases += 1

    assert total_cases == 1000, f"Expected 1,000 cases, got {total_cases}"
    assert discrepancies == 0, f"Discrepancies found in 1,000 generated cases: {discrepancies}"


# --- Test 3: Complete Rule Output Equivalence Across 3 Dedicated Fixtures ---

# --- Test 3: Complete Rule Output Equivalence Across 3 Dedicated Fixtures ---

@pytest.mark.parametrize("fixture_builder,expected_exact_rules", [
    (build_test_setup_fixture_1, 34),
    (build_test_setup_fixture_2, 5),
    (build_test_setup_fixture_3, 7),
])
def test_complete_rule_output_equivalence_multi_fixtures(fixture_builder, expected_exact_rules):
    """Validates complete mined rules output between A0, A5, Compact Bounds, and W1 ExhaustiveEnumerator.

    Codex W2.1 correction: Asserts exact rule counts (34, 5, 7) measured under support=0.1, conf=0.1, L=3.
    """
    taxonomy, programs, transactions = fixture_builder()

    runner = TreeSearchRunner(
        taxonomy=taxonomy,
        programs=programs,
        transactions=transactions,
        min_support=0.1,
        min_confidence=0.1,
        max_length=3,
    )

    res_a0 = runner.run_a0_exhaustive()
    res_a5 = runner.run_a5_cpsat()
    res_cb = runner.run_compact_bounds()
    res_cp = runner.run_compact_pruned()

    # Compare with W1 independent reference ExhaustiveEnumerator
    ref_enumerator = ExhaustiveEnumerator(
        sorted(list(taxonomy.leaf_ids)),
        transactions,
        max_length=3,
        min_support=0.1,
        min_confidence=0.1,
    )
    ref_rules, _ = ref_enumerator.evaluate_union(programs, taxonomy)

    a0_keys = {r.key for r in res_a0.rules}
    a5_keys = {r.key for r in res_a5.rules}
    cb_keys = {r.key for r in res_cb.rules}
    cp_keys = {r.key for r in res_cp.rules}
    ref_keys = {(tuple(sorted(r.antecedent)), tuple(sorted(r.consequent))) for r in ref_rules}

    assert len(a0_keys) == expected_exact_rules, (
        f"Expected exactly {expected_exact_rules} rules, got {len(a0_keys)}"
    )
    assert a0_keys == a5_keys == cb_keys == cp_keys == ref_keys, (
        "Rule set discrepancy between A0, A5, Compact Bounds, Compact Pruned, and W1 reference!"
    )

    # Verify metrics equality across all methods
    a0_map = {r.key: r for r in res_a0.rules}
    a5_map = {r.key: r for r in res_a5.rules}
    cb_map = {r.key: r for r in res_cb.rules}
    cp_map = {r.key: r for r in res_cp.rules}

    for key in a0_keys:
        r_a0 = a0_map[key]
        r_a5 = a5_map[key]
        r_cb = cb_map[key]
        r_cp = cp_map[key]

        assert abs(r_a0.support - r_a5.support) < 1e-6
        assert abs(r_a0.support - r_cb.support) < 1e-6
        assert abs(r_a0.support - r_cp.support) < 1e-6
        assert abs(r_a0.confidence - r_a5.confidence) < 1e-6
        assert abs(r_a0.confidence - r_cb.confidence) < 1e-6
        assert abs(r_a0.confidence - r_cp.confidence) < 1e-6
        assert abs(r_a0.lift - r_a5.lift) < 1e-6
        assert abs(r_a0.lift - r_cb.lift) < 1e-6
        assert abs(r_a0.lift - r_cp.lift) < 1e-6
        assert r_a0.matching_program_ids == r_a5.matching_program_ids == r_cb.matching_program_ids == r_cp.matching_program_ids


# --- Test 4: Mutation Sensitivity ---

def test_mutation_sensitivity_in_tree_search(monkeypatch):
    """Verifies that an implementation defect in A5 pruner immediately triggers discrepancy with A0."""
    taxonomy, programs, transactions = build_test_setup_fixture_1()

    runner = TreeSearchRunner(
        taxonomy=taxonomy,
        programs=programs,
        transactions=transactions,
        min_support=0.2,
        min_confidence=0.5,
        max_length=3,
    )

    orig_check = CPSATSolver.check_program_feasibility

    def corrupt_check(self, prog, assign):
        res = orig_check(self, prog, assign)
        if res.status == SolverStatus.FEASIBLE:
            res.status = SolverStatus.INFEASIBLE
        return res

    monkeypatch.setattr(CPSATSolver, "check_program_feasibility", corrupt_check)

    res_corrupted = runner.run_a5_cpsat()
    res_a0 = runner.run_a0_exhaustive()

    corrupted_keys = {r.key for r in res_corrupted.rules}
    a0_keys = {r.key for r in res_a0.rules}
    assert corrupted_keys != a0_keys, "Mutation failed: Buggy solver was not detected!"


def test_node_cap_and_time_budget_enforcement():
    """Verifies that node_cap stops search early and marks run as incomplete."""
    taxonomy, programs, transactions = build_test_setup_fixture_1()
    runner = TreeSearchRunner(
        taxonomy=taxonomy,
        programs=programs,
        transactions=transactions,
        min_support=0.1,
        min_confidence=0.1,
        max_length=3,
    )

    full_res = runner.run_a0_exhaustive()
    assert full_res.completed is True
    assert full_res.termination_reason is None
    assert full_res.total_nodes_visited > 10

    capped_res = runner.run_a0_exhaustive(node_cap=5)
    assert capped_res.completed is False
    assert capped_res.termination_reason == "node_cap_exceeded"
    assert capped_res.total_nodes_visited == 5

    capped_cb = runner.run_compact_bounds(node_cap=5)
    assert capped_cb.completed is False
    assert capped_cb.termination_reason == "node_cap_exceeded"
    assert capped_cb.total_nodes_visited == 5
