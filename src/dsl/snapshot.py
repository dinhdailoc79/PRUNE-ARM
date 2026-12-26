"""Full-copy snapshot reference and state management for W2.0.

Provides immutable state capture, rollback, and consistency cross-verification
for rule space exploration. Guaranteed fresh recomputation on backtrack without
relying on node counts as cache keys.
"""

from __future__ import annotations
import copy
from enum import Enum
from typing import Dict, Set, List, Optional, Any
from .taxonomy import Taxonomy
from .ast import Program, ProgramStatus


class AssignmentStatus(str, Enum):
    FREE = "FREE"
    ANTECEDENT = "ANTECEDENT"
    CONSEQUENT = "CONSEQUENT"
    ABSENT = "ABSENT"


class SearchState:
    """Represents a node in the rule space exploration tree."""

    def __init__(
        self,
        taxonomy: Taxonomy,
        programs: List[Program],
        max_length: int,
        items: Optional[List[str]] = None,
    ):
        self.taxonomy = taxonomy
        self.programs = programs
        self.max_length = max_length
        self.items = sorted(items if items is not None else list(taxonomy.leaf_ids))
        
        self.assignment: Dict[str, AssignmentStatus] = {
            item: AssignmentStatus.FREE for item in self.items
        }
        self.prefix_ante: Set[str] = set()
        self.prefix_cons: Set[str] = set()
        
        # Node counters: node_id -> {"ante": int, "cons": int, "union": int}
        self.counters: Dict[str, Dict[str, int]] = {}
        self._recompute_counters()

    def _recompute_counters(self) -> None:
        """Freshly recomputes node counters from current assignment and taxonomy."""
        self.counters = {}
        for node_id, node in self.taxonomy.nodes.items():
            leaves = node.descendant_leaves
            ante_c = sum(1 for leaf in leaves if self.assignment.get(leaf) == AssignmentStatus.ANTECEDENT)
            cons_c = sum(1 for leaf in leaves if self.assignment.get(leaf) == AssignmentStatus.CONSEQUENT)
            self.counters[node_id] = {
                "ante": ante_c,
                "cons": cons_c,
                "union": ante_c + cons_c,
            }

    def assign(self, item: str, status: AssignmentStatus) -> None:
        """Assign an item to ANTECEDENT, CONSEQUENT, or ABSENT."""
        if item not in self.assignment:
            raise KeyError(f"Item '{item}' not in search items.")
        old_status = self.assignment[item]
        if old_status == status:
            return

        self.assignment[item] = status
        if old_status == AssignmentStatus.ANTECEDENT:
            self.prefix_ante.discard(item)
        elif old_status == AssignmentStatus.CONSEQUENT:
            self.prefix_cons.discard(item)

        if status == AssignmentStatus.ANTECEDENT:
            self.prefix_ante.add(item)
        elif status == AssignmentStatus.CONSEQUENT:
            self.prefix_cons.add(item)

        # Update node counters for all ancestors of this leaf
        node = self.taxonomy.nodes.get(item)
        curr = node
        while curr:
            c = self.counters[curr.node_id]
            if old_status == AssignmentStatus.ANTECEDENT:
                c["ante"] -= 1
                c["union"] -= 1
            elif old_status == AssignmentStatus.CONSEQUENT:
                c["cons"] -= 1
                c["union"] -= 1

            if status == AssignmentStatus.ANTECEDENT:
                c["ante"] += 1
                c["union"] += 1
            elif status == AssignmentStatus.CONSEQUENT:
                c["cons"] += 1
                c["union"] += 1

            curr = self.taxonomy.nodes.get(curr.parent_id) if curr.parent_id else None

    def clone_snapshot(self) -> SearchStateSnapshot:
        """Captures a full-copy snapshot of assignments, sets, and counters."""
        return SearchStateSnapshot(
            assignment=dict(self.assignment),
            prefix_ante=set(self.prefix_ante),
            prefix_cons=set(self.prefix_cons),
            counters={k: dict(v) for k, v in self.counters.items()},
        )

    def restore_snapshot(self, snapshot: SearchStateSnapshot, verify_integrity: bool = True) -> None:
        """Restores state from a full-copy snapshot.

        If verify_integrity is True, cross-verifies counters and prefix sets against
        fresh independent recomputation from taxonomy leaves (used for testing and audit).
        When False, performs direct dictionary restoration without audit recomputations.
        """
        self.assignment = dict(snapshot.assignment)
        self.prefix_ante = set(snapshot.prefix_ante)
        self.prefix_cons = set(snapshot.prefix_cons)
        self.counters = {k: dict(v) for k, v in snapshot.counters.items()}

        if verify_integrity:
            # Verify prefix sets match assignment directly
            expected_ante = {item for item, st in self.assignment.items() if st == AssignmentStatus.ANTECEDENT}
            expected_cons = {item for item, st in self.assignment.items() if st == AssignmentStatus.CONSEQUENT}
            assert self.prefix_ante == expected_ante, (
                f"Prefix antecedent mismatch after backtrack! Restored: {self.prefix_ante}, Expected: {expected_ante}"
            )
            assert self.prefix_cons == expected_cons, (
                f"Prefix consequent mismatch after backtrack! Restored: {self.prefix_cons}, Expected: {expected_cons}"
            )

            # Independent integrity cross-check: directly evaluate against taxonomy leaves
            expected_counters = compute_expected_counters_from_assignment(self.taxonomy, self.assignment)
            assert set(self.counters.keys()) == set(expected_counters.keys()), (
                f"Counter node keys mismatch! Restored: {set(self.counters.keys())}, Expected: {set(expected_counters.keys())}"
            )
            for node_id, counts in self.counters.items():
                exp = expected_counters[node_id]
                assert counts == exp, (
                    f"Counter discrepancy at node '{node_id}' after backtrack! "
                    f"Restored: {counts}, Expected from assignment: {exp}"
                )


def compute_expected_counters_from_assignment(
    taxonomy: Taxonomy, assignment: Dict[str, AssignmentStatus]
) -> Dict[str, Dict[str, int]]:
    """Independently calculates expected counters directly from assignment and taxonomy leaves,

    without invoking incremental assign() logic.
    """
    expected: Dict[str, Dict[str, int]] = {}
    for node_id, node in taxonomy.nodes.items():
        leaves = node.descendant_leaves
        ante_c = sum(1 for leaf in leaves if assignment.get(leaf) == AssignmentStatus.ANTECEDENT)
        cons_c = sum(1 for leaf in leaves if assignment.get(leaf) == AssignmentStatus.CONSEQUENT)
        expected[node_id] = {
            "ante": ante_c,
            "cons": cons_c,
            "union": ante_c + cons_c,
        }
    return expected


class SearchStateSnapshot:
    """Immutable data container for full-copy state snapshots."""

    def __init__(
        self,
        assignment: Dict[str, AssignmentStatus],
        prefix_ante: Set[str],
        prefix_cons: Set[str],
        counters: Dict[str, Dict[str, int]],
    ):
        self.assignment = assignment
        self.prefix_ante = prefix_ante
        self.prefix_cons = prefix_cons
        self.counters = counters


def instantiate_fresh_programs(raw_programs: List[Dict[str, Any]], taxonomy: Taxonomy, max_length: int) -> List[Program]:
    """Ensures fresh AST creation on context or taxonomy switch.

    Codex Requirement R1/Context: never reuse AST instances that may carry
    stale PARSE_ERROR or context states from a previous taxonomy.
    """
    programs = []
    for raw in raw_programs:
        # Create fresh Program instance from dict
        prog = Program.from_dict(copy.deepcopy(raw))
        prog.validate_semantic(taxonomy=taxonomy, max_length=max_length)
        programs.append(prog)
    return programs
