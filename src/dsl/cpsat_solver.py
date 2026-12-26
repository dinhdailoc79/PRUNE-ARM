"""Baseline A5 CP-SAT solver for structural feasibility pruning.

Formulates structural constraints for Association Rule Mining as a Constraint
Programming satisfaction problem using OR-Tools CP-SAT.

Policy:
- Only INFEASIBLE prunes a program branch.
- Union branch is pruned iff ALL valid programs in the union are INFEASIBLE.
- UNKNOWN / timeout conservatively preserves the branch (never false prunes).
- MODEL_INVALID raises a run failure.

Note: This is a generic CP-SAT adaptation for structural feasibility, NOT a
reimplementation of CP4IM.
"""

from __future__ import annotations
import time
from enum import Enum
from typing import Dict, List, Set, Optional, Tuple, Any
from ortools.sat.python import cp_model

from .taxonomy import Taxonomy
from .ast import Program, ProgramStatus, Scope
from .snapshot import AssignmentStatus


class SolverStatus(str, Enum):
    FEASIBLE = "FEASIBLE"
    INFEASIBLE = "INFEASIBLE"
    UNKNOWN = "UNKNOWN"
    MODEL_INVALID = "MODEL_INVALID"


class SolverResult:
    """Holds solver outcome and diagnostic timings."""

    def __init__(
        self,
        status: SolverStatus,
        program_id: str,
        build_time_ms: float,
        solve_time_ms: float,
        total_time_ms: float,
        solution: Optional[Tuple[Set[str], Set[str]]] = None,
    ):
        self.status = status
        self.program_id = program_id
        self.build_time_ms = build_time_ms
        self.solve_time_ms = solve_time_ms
        self.total_time_ms = total_time_ms
        self.solution = solution

    def __repr__(self) -> str:
        return (
            f"SolverResult(status={self.status}, program='{self.program_id}', "
            f"build={self.build_time_ms:.2f}ms, solve={self.solve_time_ms:.2f}ms)"
        )


class CPSATSolver:
    """CP-SAT structural feasibility solver for single and multi-program ARM."""

    def __init__(self, taxonomy: Taxonomy, max_length: int, timeout_sec: float = 1.0):
        self.taxonomy = taxonomy
        self.max_length = max_length
        self.timeout_sec = timeout_sec
        self.items = sorted(list(taxonomy.leaf_ids))
        self.total_solve_time_ms = 0.0
        self.total_build_time_ms = 0.0
        self.call_count = 0
        self.timeout_count = 0

    def check_program_feasibility(
        self,
        program: Program,
        assignment: Dict[str, AssignmentStatus],
    ) -> SolverResult:
        """Checks if there exists any valid completion extending assignment that satisfies program."""
        t_start = time.perf_counter()

        # If program is syntactically invalid or already marked unsatisfiable, prune immediately
        if program.status in (ProgramStatus.PARSE_ERROR, ProgramStatus.UNSUPPORTED):
            return SolverResult(
                status=SolverStatus.INFEASIBLE,
                program_id=program.program_id,
                build_time_ms=0.0,
                solve_time_ms=0.0,
                total_time_ms=(time.perf_counter() - t_start) * 1000.0,
            )
        if program.status == ProgramStatus.UNSATISFIABLE:
            return SolverResult(
                status=SolverStatus.INFEASIBLE,
                program_id=program.program_id,
                build_time_ms=0.0,
                solve_time_ms=0.0,
                total_time_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        model = cp_model.CpModel()

        # Decision variables: x_i for Antecedent, y_i for Consequent
        x: Dict[str, cp_model.IntVar] = {}
        y: Dict[str, cp_model.IntVar] = {}

        for item in self.items:
            x[item] = model.NewBoolVar(f"x_{item}")
            y[item] = model.NewBoolVar(f"y_{item}")
            # Disjointness: item cannot be in both sides
            model.Add(x[item] + y[item] <= 1)

        # Prefix assignments
        for item, status in assignment.items():
            if status == AssignmentStatus.ANTECEDENT:
                model.Add(x[item] == 1)
                model.Add(y[item] == 0)
            elif status == AssignmentStatus.CONSEQUENT:
                model.Add(x[item] == 0)
                model.Add(y[item] == 1)
            elif status == AssignmentStatus.ABSENT:
                model.Add(x[item] == 0)
                model.Add(y[item] == 0)

        # Non-empty antecedent and consequent
        model.Add(sum(x.values()) >= 1)
        model.Add(sum(y.values()) >= 1)

        # Max rule length bound: |A| + |C| <= L
        model.Add(sum(x.values()) + sum(y.values()) <= self.max_length)

        # Encode Program Atoms
        for atom in program.atoms:
            node = self.taxonomy.nodes.get(atom.node_id)
            if not node:
                # Unknown node means model is unfulfillable or invalid
                return SolverResult(
                    status=SolverStatus.INFEASIBLE,
                    program_id=program.program_id,
                    build_time_ms=(time.perf_counter() - t_start) * 1000.0,
                    solve_time_ms=0.0,
                    total_time_ms=(time.perf_counter() - t_start) * 1000.0,
                )
            leaves = [leaf for leaf in node.descendant_leaves if leaf in self.items]
            
            if atom.scope == Scope.ANTECEDENT:
                expr = sum(x[leaf] for leaf in leaves)
            elif atom.scope == Scope.CONSEQUENT:
                expr = sum(y[leaf] for leaf in leaves)
            elif atom.scope == Scope.UNION:
                expr = sum(x[leaf] + y[leaf] for leaf in leaves)
            else:
                return SolverResult(
                    status=SolverStatus.INFEASIBLE,
                    program_id=program.program_id,
                    build_time_ms=(time.perf_counter() - t_start) * 1000.0,
                    solve_time_ms=0.0,
                    total_time_ms=(time.perf_counter() - t_start) * 1000.0,
                )

            model.Add(expr >= atom.lower)
            model.Add(expr <= atom.upper)

        t_built = time.perf_counter()
        build_time_ms = (t_built - t_start) * 1000.0

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self.timeout_sec
        # Deterministic single-thread for reproducibility
        solver.parameters.num_workers = 1

        solve_status = solver.Solve(model)
        t_solved = time.perf_counter()
        solve_time_ms = (t_solved - t_built) * 1000.0
        total_time_ms = (t_solved - t_start) * 1000.0

        self.call_count += 1
        self.total_build_time_ms += build_time_ms
        self.total_solve_time_ms += solve_time_ms

        solution = None
        if solve_status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            res_status = SolverStatus.FEASIBLE
            sol_a = {item for item in self.items if solver.Value(x[item]) == 1}
            sol_c = {item for item in self.items if solver.Value(y[item]) == 1}
            solution = (sol_a, sol_c)
        elif solve_status == cp_model.INFEASIBLE:
            res_status = SolverStatus.INFEASIBLE
        elif solve_status == cp_model.MODEL_INVALID:
            raise RuntimeError(f"CP-SAT formulation is invalid for program {program.program_id}!")
        else:
            # UNKNOWN or TIMEOUT: must conservatively preserve
            res_status = SolverStatus.UNKNOWN
            self.timeout_count += 1

        return SolverResult(
            status=res_status,
            program_id=program.program_id,
            build_time_ms=build_time_ms,
            solve_time_ms=solve_time_ms,
            total_time_ms=total_time_ms,
            solution=solution,
        )

    def check_union_feasibility(
        self,
        programs: List[Program],
        assignment: Dict[str, AssignmentStatus],
        early_stop: bool = True,
    ) -> Tuple[bool, List[SolverResult]]:
        """Checks if ANY program in the union admits a feasible completion.

        Aligned Contract with Compact 6-bounds:
        - Evaluates valid programs in the exact candidate order.
        - If early_stop is True, returns True on the first FEASIBLE or UNKNOWN candidate.
        - Prunes branch (returns False) iff EVERY valid candidate is INFEASIBLE.
        - Records the list of SolverResults for all candidates actually evaluated.
        """
        results = []
        valid_programs = [p for p in programs if p.status == ProgramStatus.VALID]
        if not valid_programs:
            return False, []

        all_infeasible = True
        for prog in valid_programs:
            res = self.check_program_feasibility(prog, assignment)
            results.append(res)
            if res.status in (SolverStatus.FEASIBLE, SolverStatus.UNKNOWN):
                all_infeasible = False
                if early_stop:
                    return True, results

        return not all_infeasible, results
