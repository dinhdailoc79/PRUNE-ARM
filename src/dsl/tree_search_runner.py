"""Tree search exploration runners for ARM under structural constraints (W2.0).

Implements:
- Baseline A0: Exhaustive reference enumeration
- Baseline A5: Tree search with CP-SAT feasibility pruner + Full-copy snapshot rollback

Ensures:
- Exact set equality of output rules between A0 and A5
- Support/confidence calculated via reference metrics on complete rules
- Separation of exact union results from fallback policies
"""

from __future__ import annotations
import time
from typing import Dict, List, Set, Tuple, Optional, Any
from .taxonomy import Taxonomy
from .ast import Program, ProgramStatus
from .interpreter import evaluate_program
from .metrics import compute_rule_metrics, compute_itemset_support
from .snapshot import SearchState, AssignmentStatus, SearchStateSnapshot
from .cpsat_solver import CPSATSolver
from .compact_bounds import CompactBoundsPropagator


class RuleResult:
    """Represents a mined association rule with metrics and program match mask."""

    def __init__(
        self,
        antecedent: Tuple[str, ...],
        consequent: Tuple[str, ...],
        support: float,
        confidence: float,
        lift: float,
        matching_program_ids: List[str],
    ):
        self.antecedent = tuple(sorted(antecedent))
        self.consequent = tuple(sorted(consequent))
        self.support = support
        self.confidence = confidence
        self.lift = lift
        self.matching_program_ids = sorted(matching_program_ids)

    @property
    def key(self) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        return (self.antecedent, self.consequent)

    def __repr__(self) -> str:
        ante_str = ",".join(self.antecedent)
        cons_str = ",".join(self.consequent)
        return f"{{{ante_str}}} => {{{cons_str}}} (supp={self.support:.3f}, conf={self.confidence:.3f})"


class SearchRunSummary:
    """Contains diagnostic logs, output rules, and non-overlapping profiling breakdown."""

    def __init__(self, mode: str):
        self.mode = mode
        self.total_nodes_visited = 0
        self.total_branches_pruned = 0
        self.solver_calls = 0
        self.solver_build_time_ms = 0.0
        self.solver_solve_time_ms = 0.0

        # Fine-grained, non-overlapping timing breakdown (ms)
        self.preprocessing_ms = 0.0
        self.oracle_ms = 0.0
        self.support_counting_ms = 0.0
        self.snapshot_restore_ms = 0.0
        self.traversal_other_ms = 0.0
        self.output_materialization_ms = 0.0
        self.total_runtime_seconds = 0.0

        self.rules: List[RuleResult] = []
        self.is_fallback_invoked = False
        self.reduction_metadata: Optional[Dict[str, Any]] = None
        self.completed: bool = True
        self.termination_reason: Optional[str] = None

    @property
    def output_serialization_ms(self) -> float:
        """Backward-compatibility alias for output_materialization_ms."""
        return self.output_materialization_ms

    @output_serialization_ms.setter
    def output_serialization_ms(self, val: float) -> None:
        self.output_materialization_ms = val

    @property
    def total_runtime_ms(self) -> float:
        return self.total_runtime_seconds * 1000.0

    @property
    def oracle_fraction_p(self) -> float:
        """Fraction of total runtime spent in oracle propagation: p = oracle_ms / total_ms."""
        tot = self.total_runtime_ms
        return (self.oracle_ms / tot) if tot > 0 else 0.0

    @property
    def amdahl_s_max(self) -> float:
        """Theoretical maximum overall speedup from speeding up oracle infinitely: 1 / (1 - p)."""
        p = self.oracle_fraction_p
        return (1.0 / (1.0 - p)) if p < 1.0 else float("inf")


class TreeSearchRunner:
    """Executes rule search across item assignments with optional CP-SAT or Compact pruning."""

    def __init__(
        self,
        taxonomy: Taxonomy,
        programs: List[Program],
        transactions: List[Set[str]],
        min_support: float = 0.0,
        min_confidence: float = 0.0,
        max_length: int = 4,
        verify_snapshot_integrity: bool = False,
    ):
        self.taxonomy = taxonomy
        self.programs = programs
        self.transactions = transactions
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.max_length = max_length
        self.verify_snapshot_integrity = verify_snapshot_integrity
        self.items = sorted(list(taxonomy.leaf_ids))

    def run_a0_exhaustive(
        self,
        node_cap: Optional[int] = None,
        time_budget_sec: Optional[float] = None,
    ) -> SearchRunSummary:
        """Baseline A0: Exhaustive reference enumeration."""
        return self._run_search(
            prune_mode="none",
            node_cap=node_cap,
            time_budget_sec=time_budget_sec,
        )

    def run_a5_cpsat(
        self,
        timeout_sec: float = 1.0,
        node_cap: Optional[int] = None,
        time_budget_sec: Optional[float] = None,
    ) -> SearchRunSummary:
        """Baseline A5: Tree search guided by CP-SAT structural feasibility pruner."""
        return self._run_search(
            prune_mode="cpsat",
            timeout_sec=timeout_sec,
            node_cap=node_cap,
            time_budget_sec=time_budget_sec,
        )

    def run_compact_bounds(
        self,
        node_cap: Optional[int] = None,
        time_budget_sec: Optional[float] = None,
    ) -> SearchRunSummary:
        """6-bound baseline: Tree search guided by linear-time interval propagator."""
        return self._run_search(
            prune_mode="compact",
            node_cap=node_cap,
            time_budget_sec=time_budget_sec,
        )

    def run_compact_pruned(
        self,
        node_cap: Optional[int] = None,
        time_budget_sec: Optional[float] = None,
    ) -> SearchRunSummary:
        """6-bound candidate-pruned baseline: Tree search guided by interval propagator after deduplication & dominance pruning."""
        return self._run_search(
            prune_mode="compact_pruned",
            node_cap=node_cap,
            time_budget_sec=time_budget_sec,
        )

    def _run_search(
        self,
        prune_mode: str = "none",
        timeout_sec: float = 1.0,
        use_cpsat: Optional[bool] = None,
        node_cap: Optional[int] = None,
        time_budget_sec: Optional[float] = None,
    ) -> SearchRunSummary:
        # Backward compatibility for use_cpsat parameter
        if use_cpsat is not None:
            prune_mode = "cpsat" if use_cpsat else "none"

        mode_name_map = {
            "none": "A0_EXHAUSTIVE",
            "cpsat": "A5_CPSAT",
            "compact": "COMPACT_BOUNDS",
            "compact_pruned": "COMPACT_PRUNED",
        }
        mode_name = mode_name_map.get(prune_mode, prune_mode.upper())
        summary = SearchRunSummary(mode=mode_name)
        t_start = time.perf_counter()

        t_prep = time.perf_counter()
        valid_programs = [p for p in self.programs if p.status == ProgramStatus.VALID]
        if not valid_programs:
            # Union of invalid/unsatisfiable programs is strictly empty
            summary.preprocessing_ms = (time.perf_counter() - t_prep) * 1000.0
            summary.total_runtime_seconds = time.perf_counter() - t_start
            return summary

        # For compact_pruned, perform candidate deduplication and interval dominance reduction
        pruning_programs = valid_programs
        if prune_mode == "compact_pruned":
            from .compact_bounds import reduce_candidate_programs
            pruning_programs, red_meta = reduce_candidate_programs(valid_programs, self.taxonomy, self.max_length)
            summary.reduction_metadata = red_meta

        state = SearchState(
            taxonomy=self.taxonomy,
            programs=valid_programs,
            max_length=self.max_length,
            items=self.items,
        )

        solver = CPSATSolver(self.taxonomy, self.max_length, timeout_sec=timeout_sec) if prune_mode == "cpsat" else None
        propagator = CompactBoundsPropagator(self.taxonomy, self.max_length) if prune_mode in ("compact", "compact_pruned") else None
        summary.preprocessing_ms = (time.perf_counter() - t_prep) * 1000.0

        collected_rules: Dict[Tuple[Tuple[str, ...], Tuple[str, ...]], RuleResult] = {}

        def dfs(item_idx: int) -> None:
            summary.total_nodes_visited += 1

            if node_cap is not None and summary.total_nodes_visited >= node_cap:
                summary.completed = False
                summary.termination_reason = "node_cap_exceeded"
                return

            if time_budget_sec is not None and (time.perf_counter() - t_start) >= time_budget_sec:
                summary.completed = False
                summary.termination_reason = "time_budget_exceeded"
                return

            # Length bound check
            if len(state.prefix_ante) + len(state.prefix_cons) > self.max_length:
                summary.total_branches_pruned += 1
                return

            # Structural Feasibility Pruning via CP-SAT or Compact Bounds
            if item_idx > 0:
                if prune_mode == "cpsat" and solver is not None:
                    t_o = time.perf_counter()
                    is_feasible, _ = solver.check_union_feasibility(valid_programs, state.assignment, early_stop=True)
                    summary.oracle_ms += (time.perf_counter() - t_o) * 1000.0
                    if not is_feasible:
                        summary.total_branches_pruned += 1
                        return
                elif prune_mode in ("compact", "compact_pruned") and propagator is not None:
                    t_o = time.perf_counter()
                    is_feasible = propagator.evaluate_union(pruning_programs, state.assignment, early_stop=True)
                    summary.oracle_ms += (time.perf_counter() - t_o) * 1000.0
                    if not is_feasible:
                        summary.total_branches_pruned += 1
                        return

            # Base case: all items assigned
            if item_idx == len(self.items):
                ante = tuple(sorted(state.prefix_ante))
                cons = tuple(sorted(state.prefix_cons))
                if len(ante) >= 1 and len(cons) >= 1 and len(ante) + len(cons) <= self.max_length:
                    # Evaluate constraint satisfaction against all original valid programs
                    matching_pids = []
                    for prog in valid_programs:
                        if evaluate_program(prog, set(ante), set(cons), self.taxonomy):
                            matching_pids.append(prog.program_id)

                    if matching_pids:
                        t_s = time.perf_counter()
                        supp, conf, lift = compute_rule_metrics(set(ante), set(cons), self.transactions)
                        summary.support_counting_ms += (time.perf_counter() - t_s) * 1000.0

                        if supp >= self.min_support and conf >= self.min_confidence:
                            t_out = time.perf_counter()
                            r_key = (ante, cons)
                            if r_key not in collected_rules:
                                collected_rules[r_key] = RuleResult(
                                    antecedent=ante,
                                    consequent=cons,
                                    support=supp,
                                    confidence=conf,
                                    lift=lift,
                                    matching_program_ids=matching_pids,
                                )
                            summary.output_materialization_ms += (time.perf_counter() - t_out) * 1000.0
                return

            curr_item = self.items[item_idx]

            # Branch 1: ABSENT
            t_snap = time.perf_counter()
            snapshot = state.clone_snapshot()
            summary.snapshot_restore_ms += (time.perf_counter() - t_snap) * 1000.0

            state.assign(curr_item, AssignmentStatus.ABSENT)
            dfs(item_idx + 1)
            if not summary.completed:
                return

            t_snap = time.perf_counter()
            state.restore_snapshot(snapshot, verify_integrity=self.verify_snapshot_integrity)
            summary.snapshot_restore_ms += (time.perf_counter() - t_snap) * 1000.0

            # Branch 2: ANTECEDENT (if budget allows)
            if len(state.prefix_ante) + len(state.prefix_cons) < self.max_length:
                t_snap = time.perf_counter()
                snapshot = state.clone_snapshot()
                summary.snapshot_restore_ms += (time.perf_counter() - t_snap) * 1000.0

                state.assign(curr_item, AssignmentStatus.ANTECEDENT)
                dfs(item_idx + 1)
                if not summary.completed:
                    return

                t_snap = time.perf_counter()
                state.restore_snapshot(snapshot, verify_integrity=self.verify_snapshot_integrity)
                summary.snapshot_restore_ms += (time.perf_counter() - t_snap) * 1000.0

            # Branch 3: CONSEQUENT (if budget allows)
            if len(state.prefix_ante) + len(state.prefix_cons) < self.max_length:
                t_snap = time.perf_counter()
                snapshot = state.clone_snapshot()
                summary.snapshot_restore_ms += (time.perf_counter() - t_snap) * 1000.0

                state.assign(curr_item, AssignmentStatus.CONSEQUENT)
                dfs(item_idx + 1)
                if not summary.completed:
                    return

                t_snap = time.perf_counter()
                state.restore_snapshot(snapshot, verify_integrity=self.verify_snapshot_integrity)
                summary.snapshot_restore_ms += (time.perf_counter() - t_snap) * 1000.0

        dfs(0)

        t_mat = time.perf_counter()
        summary.rules = list(collected_rules.values())
        summary.output_materialization_ms += (time.perf_counter() - t_mat) * 1000.0

        total_time_ms = (time.perf_counter() - t_start) * 1000.0
        summary.total_runtime_seconds = total_time_ms / 1000.0

        # Traversal-other captures the remainder (recursion, loop, status updates)
        accounted_ms = (
            summary.preprocessing_ms
            + summary.oracle_ms
            + summary.support_counting_ms
            + summary.snapshot_restore_ms
            + summary.output_materialization_ms
        )
        summary.traversal_other_ms = max(0.0, total_time_ms - accounted_ms)

        if solver:
            summary.solver_calls = solver.call_count
            summary.solver_build_time_ms = solver.total_build_time_ms
            summary.solver_solve_time_ms = solver.total_solve_time_ms

        return summary
