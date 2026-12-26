"""Unit tests for Full-Copy Snapshot reference and context isolation (W2.0).

Tests:
- Deep snapshot capture and restoration
- Counter and assignment integrity cross-check against fresh recomputation
- Fresh AST creation on taxonomy context switch (preventing stale PARSE_ERROR reuse)
"""

import pytest
from src.dsl.taxonomy import Taxonomy
from src.dsl.ast import Program, ProgramStatus
from src.dsl.snapshot import (
    SearchState,
    AssignmentStatus,
    instantiate_fresh_programs,
)


@pytest.fixture
def base_taxonomy():
    return Taxonomy.from_dict({
        "nodes": [
            {"id": "root", "parent": None, "is_leaf": False},
            {"id": "cat_a", "parent": "root", "is_leaf": False},
            {"id": "a1", "parent": "cat_a", "is_leaf": True},
            {"id": "a2", "parent": "cat_a", "is_leaf": True},
        ]
    })


def test_snapshot_capture_and_restore(base_taxonomy):
    prog = Program.from_dict({
        "program_id": "test_p",
        "atoms": [{"node_id": "root", "scope": "union", "lower": 1, "upper": 2}],
    })
    prog.validate_semantic(base_taxonomy, max_length=2)

    state = SearchState(base_taxonomy, [prog], max_length=2)
    state.assign("a1", AssignmentStatus.ANTECEDENT)

    # Capture snapshot at a1=ANTECEDENT
    snap = state.clone_snapshot()
    assert state.counters["root"]["ante"] == 1
    assert state.counters["root"]["union"] == 1

    # Advance branch: a2=CONSEQUENT
    state.assign("a2", AssignmentStatus.CONSEQUENT)
    assert state.counters["root"]["ante"] == 1
    assert state.counters["root"]["cons"] == 1
    assert state.counters["root"]["union"] == 2

    # Backtrack using snapshot
    state.restore_snapshot(snap)
    assert state.assignment["a1"] == AssignmentStatus.ANTECEDENT
    assert state.assignment["a2"] == AssignmentStatus.FREE
    assert state.counters["root"]["ante"] == 1
    assert state.counters["root"]["cons"] == 0
    assert state.counters["root"]["union"] == 1


def test_taxonomy_context_switch_requires_fresh_ast():
    """Validates Codex item 1: Program requiring node 'd' must be freshly instantiated

    when taxonomy changes from {a,b,c} to {a,b,c,d}.
    """
    raw_prog = {
        "program_id": "prog_d",
        "atoms": [{"node_id": "d", "scope": "antecedent", "lower": 1, "upper": 1}],
    }

    tax_small = Taxonomy.from_dict({
        "nodes": [
            {"id": "root", "parent": None, "is_leaf": False},
            {"id": "a", "parent": "root", "is_leaf": True},
            {"id": "b", "parent": "root", "is_leaf": True},
            {"id": "c", "parent": "root", "is_leaf": True},
        ]
    })

    tax_extended = Taxonomy.from_dict({
        "nodes": [
            {"id": "root", "parent": None, "is_leaf": False},
            {"id": "a", "parent": "root", "is_leaf": True},
            {"id": "b", "parent": "root", "is_leaf": True},
            {"id": "c", "parent": "root", "is_leaf": True},
            {"id": "d", "parent": "root", "is_leaf": True},
        ]
    })

    # In tax_small, node 'd' is missing -> PARSE_ERROR
    progs_small = instantiate_fresh_programs([raw_prog], tax_small, max_length=2)
    assert progs_small[0].status == ProgramStatus.PARSE_ERROR

    # If someone reuses the same object on tax_extended without re-instantiation,
    # the guard retains PARSE_ERROR:
    reused_prog = progs_small[0]
    reused_prog.validate_semantic(tax_extended, max_length=2)
    assert reused_prog.status == ProgramStatus.PARSE_ERROR  # demonstrates stale state bug

    # Using instantiate_fresh_programs creates a clean AST that validates properly:
    progs_extended = instantiate_fresh_programs([raw_prog], tax_extended, max_length=2)
    assert progs_extended[0].status == ProgramStatus.VALID  # Correct behavior


def test_snapshot_counter_mutation_detected(monkeypatch):
    """F1 verification: A mutation corrupting a non-root counter during assign()

    must be immediately caught by restore_snapshot's independent verification.
    """
    tax = Taxonomy.from_dict({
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
    prog = Program.from_dict({
        "program_id": "test_p",
        "atoms": [{"node_id": "root", "scope": "union", "lower": 1, "upper": 3}],
    })
    prog.validate_semantic(tax, max_length=3)

    # Monkeypatch assign to inject a double-count bug on dept_1
    orig_assign = SearchState.assign

    def buggy_assign(self, item, status):
        old = self.assignment[item]
        orig_assign(self, item, status)
        if item == "item_a":
            delta = int(status == AssignmentStatus.ANTECEDENT) - int(old == AssignmentStatus.ANTECEDENT)
            self.counters["dept_1"]["ante"] += delta
            self.counters["dept_1"]["union"] += delta

    monkeypatch.setattr(SearchState, "assign", buggy_assign)

    state = SearchState(tax, [prog], 3)
    state.assign("item_a", AssignmentStatus.ANTECEDENT)
    snap = state.clone_snapshot()
    state.assign("item_c", AssignmentStatus.CONSEQUENT)

    # restore_snapshot must raise AssertionError because snap contains corrupted counts
    # that disagree with independent recomputation from assignment!
    with pytest.raises(AssertionError, match="Counter discrepancy at node 'dept_1'"):
        state.restore_snapshot(snap)


def test_independent_fixture_expected_counts():
    """Validates that independent counter computation strictly matches manual ground truth."""
    tax = Taxonomy.from_dict({
        "nodes": [
            {"id": "root", "parent": None, "is_leaf": False},
            {"id": "group_1", "parent": "root", "is_leaf": False},
            {"id": "group_2", "parent": "root", "is_leaf": False},
            {"id": "i1", "parent": "group_1", "is_leaf": True},
            {"id": "i2", "parent": "group_1", "is_leaf": True},
            {"id": "i3", "parent": "group_2", "is_leaf": True},
        ]
    })
    assignment = {
        "i1": AssignmentStatus.ANTECEDENT,
        "i2": AssignmentStatus.FREE,
        "i3": AssignmentStatus.CONSEQUENT,
    }
    from src.dsl.snapshot import compute_expected_counters_from_assignment
    expected = compute_expected_counters_from_assignment(tax, assignment)

    # Manually specified ground-truth expectations:
    assert expected["i1"] == {"ante": 1, "cons": 0, "union": 1}
    assert expected["i2"] == {"ante": 0, "cons": 0, "union": 0}
    assert expected["i3"] == {"ante": 0, "cons": 1, "union": 1}
    assert expected["group_1"] == {"ante": 1, "cons": 0, "union": 1}
    assert expected["group_2"] == {"ante": 0, "cons": 1, "union": 1}
    assert expected["root"] == {"ante": 1, "cons": 1, "union": 2}


def test_snapshot_restore_modes_equivalence(base_taxonomy):
    """Verifies that verify_integrity=False and verify_integrity=True produce identical state,

    and that verify_integrity=False bypasses audit checks in production loops.
    """
    prog = Program.from_dict({
        "program_id": "test_p",
        "atoms": [{"node_id": "root", "scope": "union", "lower": 1, "upper": 2}],
    })
    prog.validate_semantic(base_taxonomy, max_length=2)

    state1 = SearchState(base_taxonomy, [prog], max_length=2)
    state1.assign("a1", AssignmentStatus.ANTECEDENT)
    snap = state1.clone_snapshot()

    state1.assign("a2", AssignmentStatus.CONSEQUENT)
    state2 = SearchState(base_taxonomy, [prog], max_length=2)
    state2.assign("a1", AssignmentStatus.ANTECEDENT)
    state2.assign("a2", AssignmentStatus.CONSEQUENT)

    # Restore state1 without audit verification (production mode)
    state1.restore_snapshot(snap, verify_integrity=False)
    # Restore state2 with audit verification (audit mode)
    state2.restore_snapshot(snap, verify_integrity=True)

    assert state1.assignment == state2.assignment
    assert state1.prefix_ante == state2.prefix_ante
    assert state1.prefix_cons == state2.prefix_cons
    assert state1.counters == state2.counters


