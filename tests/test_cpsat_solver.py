"""Unit tests for Baseline A5 CP-SAT feasibility pruner (W2.0).

Tests:
- Structural feasibility checks on prefixes
- Strict pruner policy: only INFEASIBLE prunes, UNKNOWN preserves branch
- Multi-program union policy
- Diagnostic timings and call counters
"""

import pytest
from src.dsl.taxonomy import Taxonomy
from src.dsl.ast import Program
from src.dsl.snapshot import AssignmentStatus
from src.dsl.cpsat_solver import CPSATSolver, SolverStatus


@pytest.fixture
def sample_taxonomy():
    tax_dict = {
        "nodes": [
            {"id": "root", "parent": None, "is_leaf": False},
            {"id": "cat_a", "parent": "root", "is_leaf": False},
            {"id": "cat_b", "parent": "root", "is_leaf": False},
            {"id": "item_1", "parent": "cat_a", "is_leaf": True},
            {"id": "item_2", "parent": "cat_a", "is_leaf": True},
            {"id": "item_3", "parent": "cat_b", "is_leaf": True},
            {"id": "item_4", "parent": "cat_b", "is_leaf": True},
        ]
    }
    return Taxonomy.from_dict(tax_dict)


def test_cpsat_feasible_prefix(sample_taxonomy):
    prog_dict = {
        "program_id": "prog_1",
        "atoms": [
            {"node_id": "cat_a", "scope": "antecedent", "lower": 1, "upper": 2},
            {"node_id": "cat_b", "scope": "consequent", "lower": 1, "upper": 2},
        ],
    }
    prog = Program.from_dict(prog_dict)
    prog.validate_semantic(sample_taxonomy, max_length=4)

    solver = CPSATSolver(sample_taxonomy, max_length=4)
    assignment = {
        "item_1": AssignmentStatus.ANTECEDENT,
        "item_2": AssignmentStatus.FREE,
        "item_3": AssignmentStatus.CONSEQUENT,
        "item_4": AssignmentStatus.FREE,
    }
    res = solver.check_program_feasibility(prog, assignment)
    assert res.status == SolverStatus.FEASIBLE
    assert res.solution is not None
    sol_ante, sol_cons = res.solution
    assert "item_1" in sol_ante
    assert "item_3" in sol_cons
    assert res.build_time_ms >= 0.0
    assert res.solve_time_ms >= 0.0


def test_cpsat_infeasible_prefix_exceeds_length(sample_taxonomy):
    prog_dict = {
        "program_id": "prog_len",
        "atoms": [{"node_id": "root", "scope": "union", "lower": 1, "upper": 2}],
    }
    prog = Program.from_dict(prog_dict)
    prog.validate_semantic(sample_taxonomy, max_length=2)

    solver = CPSATSolver(sample_taxonomy, max_length=2)
    # Assign 3 items already -> impossible to complete rule of length <= 2
    assignment = {
        "item_1": AssignmentStatus.ANTECEDENT,
        "item_2": AssignmentStatus.ANTECEDENT,
        "item_3": AssignmentStatus.CONSEQUENT,
        "item_4": AssignmentStatus.FREE,
    }
    res = solver.check_program_feasibility(prog, assignment)
    assert res.status == SolverStatus.INFEASIBLE


def test_cpsat_infeasible_prefix_violates_atom_bound(sample_taxonomy):
    prog_dict = {
        "program_id": "prog_bound",
        "atoms": [{"node_id": "cat_a", "scope": "antecedent", "lower": 0, "upper": 1}],
    }
    prog = Program.from_dict(prog_dict)
    prog.validate_semantic(sample_taxonomy, max_length=4)

    solver = CPSATSolver(sample_taxonomy, max_length=4)
    # Assign 2 items from cat_a to antecedent -> violates upper bound 1
    assignment = {
        "item_1": AssignmentStatus.ANTECEDENT,
        "item_2": AssignmentStatus.ANTECEDENT,
        "item_3": AssignmentStatus.FREE,
        "item_4": AssignmentStatus.FREE,
    }
    res = solver.check_program_feasibility(prog, assignment)
    assert res.status == SolverStatus.INFEASIBLE


def test_cpsat_union_policy(sample_taxonomy):
    # Program 1: demands item_1 and item_2 in ante
    p1 = Program.from_dict({
        "program_id": "p1",
        "atoms": [{"node_id": "cat_a", "scope": "antecedent", "lower": 2, "upper": 2}],
    })
    p1.validate_semantic(sample_taxonomy, max_length=4)

    # Program 2: demands item_3 and item_4 in cons
    p2 = Program.from_dict({
        "program_id": "p2",
        "atoms": [{"node_id": "cat_b", "scope": "consequent", "lower": 2, "upper": 2}],
    })
    p2.validate_semantic(sample_taxonomy, max_length=4)

    solver = CPSATSolver(sample_taxonomy, max_length=4)

    # Prefix: item_1 is ABSENT -> p1 becomes INFEASIBLE, but p2 can still be FEASIBLE!
    assignment_partial = {
        "item_1": AssignmentStatus.ABSENT,
        "item_2": AssignmentStatus.FREE,
        "item_3": AssignmentStatus.FREE,
        "item_4": AssignmentStatus.FREE,
    }
    is_feasible, results = solver.check_union_feasibility([p1, p2], assignment_partial)
    assert is_feasible is True  # preserved because p2 is still feasible!
    res_dict = {r.program_id: r.status for r in results}
    assert res_dict["p1"] == SolverStatus.INFEASIBLE
    assert res_dict["p2"] == SolverStatus.FEASIBLE

    # Prefix: both item_1 and item_3 are ABSENT -> both p1 and p2 become INFEASIBLE!
    assignment_all_infeasible = {
        "item_1": AssignmentStatus.ABSENT,
        "item_2": AssignmentStatus.FREE,
        "item_3": AssignmentStatus.ABSENT,
        "item_4": AssignmentStatus.FREE,
    }
    is_feasible_all, results_all = solver.check_union_feasibility([p1, p2], assignment_all_infeasible)
    assert is_feasible_all is False  # Pruned because ALL programs in union are INFEASIBLE!


def test_cpsat_policy_forced_unknown(monkeypatch, sample_taxonomy):
    """Reviewer probe test: Forced UNKNOWN must safely preserve branches, matching A0 output."""
    from ortools.sat.python import cp_model
    from src.dsl.tree_search_runner import TreeSearchRunner

    p1 = Program.from_dict({
        "program_id": "p1",
        "atoms": [{"node_id": "cat_a", "scope": "antecedent", "lower": 1, "upper": 2}],
    })
    p1.validate_semantic(sample_taxonomy, max_length=3)

    transactions = [
        {"item_1", "item_3"},
        {"item_1", "item_2", "item_3"},
    ]

    runner = TreeSearchRunner(sample_taxonomy, [p1], transactions, max_length=3)
    a0_res = runner.run_a0_exhaustive()

    # Force CpSolver.Solve to return UNKNOWN
    monkeypatch.setattr(cp_model.CpSolver, "Solve", lambda self, model: cp_model.UNKNOWN)

    unknown_res = runner.run_a5_cpsat()
    a0_keys = {r.key for r in a0_res.rules}
    unknown_keys = {r.key for r in unknown_res.rules}
    assert unknown_keys == a0_keys, "Forced UNKNOWN failed to preserve all valid A0 rules!"


def test_cpsat_policy_forced_model_invalid(monkeypatch, sample_taxonomy):
    """Reviewer probe test: Forced MODEL_INVALID must raise RuntimeError."""
    from ortools.sat.python import cp_model

    p1 = Program.from_dict({
        "program_id": "p1",
        "atoms": [{"node_id": "cat_a", "scope": "antecedent", "lower": 1, "upper": 2}],
    })
    p1.validate_semantic(sample_taxonomy, max_length=3)

    solver = CPSATSolver(sample_taxonomy, max_length=3)
    monkeypatch.setattr(cp_model.CpSolver, "Solve", lambda self, model: cp_model.MODEL_INVALID)

    with pytest.raises(RuntimeError, match="CP-SAT formulation is invalid"):
        solver.check_program_feasibility(p1, {})


def test_cpsat_union_early_stop(sample_taxonomy):
    """Verifies that CP-SAT union stops early on first feasible candidate when early_stop=True."""
    p1 = Program.from_dict({
        "program_id": "p1_feasible_early",
        "atoms": [{"node_id": "cat_a", "scope": "antecedent", "lower": 1, "upper": 2}],
    })
    p1.validate_semantic(sample_taxonomy, max_length=3)

    p2 = Program.from_dict({
        "program_id": "p2_feasible_late",
        "atoms": [{"node_id": "cat_b", "scope": "consequent", "lower": 1, "upper": 2}],
    })
    p2.validate_semantic(sample_taxonomy, max_length=3)

    solver = CPSATSolver(sample_taxonomy, max_length=3)
    assign = {"item_1": AssignmentStatus.FREE, "item_2": AssignmentStatus.FREE, "item_3": AssignmentStatus.FREE, "item_4": AssignmentStatus.FREE}

    # early_stop=True stops after first program
    is_feas_early, res_early = solver.check_union_feasibility([p1, p2], assign, early_stop=True)
    assert is_feas_early is True
    assert len(res_early) == 1
    assert res_early[0].program_id == "p1_feasible_early"

    # early_stop=False evaluates both programs
    is_feas_all, res_all = solver.check_union_feasibility([p1, p2], assign, early_stop=False)
    assert is_feas_all is True
    assert len(res_all) == 2


