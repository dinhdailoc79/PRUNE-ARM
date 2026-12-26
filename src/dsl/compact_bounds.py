"""Compact 6-bound representation and linear-time interval propagation (W2.0).

Theoretical inquiry from Codex Review:
- Single-program: Feasible (a, b) counts on a laminar taxonomy form an integral
  2D polymatroid with 6 bounds:
    la <= a <= ua,  lb <= b <= ub,  ls <= a + b <= us.
  Residual feasibility is solvable in O(|T|) linear time via bottom-up propagation.
- Multi-program Union: The union of M programs is NOT closed under the 6-bound family.
  A single 6-bound summary of the union introduces spurious false positives.
  Independent M-program linear propagation runs in O(M * |T|) time.
"""

from __future__ import annotations
import time
from dataclasses import dataclass
from typing import Dict, List, Set, Optional, Tuple, Any
from .taxonomy import Taxonomy
from .ast import Program, ProgramStatus, Scope
from .snapshot import AssignmentStatus


@dataclass
class Box6:
    """Represents the 6 integer bounds on antecedent, consequent, and union counts."""
    la: int
    ua: int
    lb: int
    ub: int
    ls: int
    us: int

    def is_empty(self) -> bool:
        return self.la > self.ua or self.lb > self.ub or self.ls > self.us

    def normalize(self) -> Box6:
        """Tightly couples the bounds using 2D polymatroid constraints."""
        la, ua = self.la, self.ua
        lb, ub = self.lb, self.ub
        ls, us = self.ls, self.us

        ls = max(ls, la + lb)
        us = min(us, ua + ub)
        la = max(la, ls - ub)
        ua = min(ua, us - lb)
        lb = max(lb, ls - ua)
        ub = min(ub, us - la)

        return Box6(la=la, ua=ua, lb=lb, ub=ub, ls=ls, us=us)

    def intersect(self, other: Box6) -> Box6:
        res = Box6(
            la=max(self.la, other.la),
            ua=min(self.ua, other.ua),
            lb=max(self.lb, other.lb),
            ub=min(self.ub, other.ub),
            ls=max(self.ls, other.ls),
            us=min(self.us, other.us),
        )
        return res.normalize()

    def points(self) -> Set[Tuple[int, int]]:
        """Returns all integer points (a, b) satisfying the 6 bounds."""
        if self.is_empty():
            return set()
        norm = self.normalize()
        if norm.is_empty():
            return set()
        pts = set()
        for a in range(norm.la, norm.ua + 1):
            for b in range(norm.lb, norm.ub + 1):
                if norm.ls <= a + b <= norm.us:
                    pts.add((a, b))
        return pts


class CompactBoundsPropagator:
    """Linear-time bottom-up 6-bound propagator for structural feasibility."""

    def __init__(self, taxonomy: Taxonomy, max_length: int):
        self.taxonomy = taxonomy
        self.max_length = max_length
        self.items = sorted(list(taxonomy.leaf_ids))

    def evaluate_single_program(
        self,
        program: Program,
        assignment: Dict[str, AssignmentStatus],
    ) -> bool:
        """Determines if a single program admits any completion in O(|T|) time."""
        if program.status != ProgramStatus.VALID:
            return False

        # Node atoms lookup
        node_atoms: Dict[str, List] = {}
        for atom in program.atoms:
            node_atoms.setdefault(atom.node_id, []).append(atom)

        # Topological bottom-up order (post-order traversal)
        boxes: Dict[str, Box6] = {}

        for node_id in self._postorder_traversal():
            node = self.taxonomy.nodes[node_id]

            if node.is_leaf:
                # Leaf base case
                status = assignment.get(node_id, AssignmentStatus.FREE)
                if status == AssignmentStatus.ANTECEDENT:
                    base = Box6(la=1, ua=1, lb=0, ub=0, ls=1, us=1)
                elif status == AssignmentStatus.CONSEQUENT:
                    base = Box6(la=0, ua=0, lb=1, ub=1, ls=1, us=1)
                elif status == AssignmentStatus.ABSENT:
                    base = Box6(la=0, ua=0, lb=0, ub=0, ls=0, us=0)
                else: # FREE
                    base = Box6(la=0, ua=1, lb=0, ub=1, ls=0, us=1)
            else:
                # Internal node: Minkowski sum of children
                children = [c for c in node.children if c in self.taxonomy.nodes]
                sum_la = sum(boxes[c].la for c in children)
                sum_ua = sum(boxes[c].ua for c in children)
                sum_lb = sum(boxes[c].lb for c in children)
                sum_ub = sum(boxes[c].ub for c in children)
                sum_ls = sum(boxes[c].ls for c in children)
                sum_us = sum(boxes[c].us for c in children)
                base = Box6(la=sum_la, ua=sum_ua, lb=sum_lb, ub=sum_ub, ls=sum_ls, us=sum_us)

            # Intersect with local atoms at this node
            curr_box = base.normalize()
            if node_id in node_atoms:
                for atom in node_atoms[node_id]:
                    if atom.scope == Scope.ANTECEDENT:
                        atom_box = Box6(la=atom.lower, ua=atom.upper, lb=0, ub=self.max_length, ls=0, us=self.max_length)
                    elif atom.scope == Scope.CONSEQUENT:
                        atom_box = Box6(la=0, ua=self.max_length, lb=atom.lower, ub=atom.upper, ls=0, us=self.max_length)
                    elif atom.scope == Scope.UNION:
                        atom_box = Box6(la=0, ua=self.max_length, lb=0, ub=self.max_length, ls=atom.lower, us=atom.upper)
                    else:
                        return False
                    curr_box = curr_box.intersect(atom_box)
                    if curr_box.is_empty():
                        return False

            boxes[node_id] = curr_box
            if curr_box.is_empty():
                return False

        # Root global conditions: |A| >= 1, |C| >= 1, |A| + |C| <= L
        root_id = self.taxonomy.root_id
        if not root_id or root_id not in boxes:
            return False
        root_box = boxes[root_id]
        global_root_cond = Box6(la=1, ua=self.max_length, lb=1, ub=self.max_length, ls=2, us=self.max_length)
        final_box = root_box.intersect(global_root_cond)

        return not final_box.is_empty()

    def evaluate_union(
        self,
        programs: List[Program],
        assignment: Dict[str, AssignmentStatus],
        early_stop: bool = True,
    ) -> bool:
        """Evaluates union feasibility across M programs in O(M * |T|) time."""
        for prog in programs:
            if self.evaluate_single_program(prog, assignment):
                if early_stop:
                    return True
        return False if early_stop else any(self.evaluate_single_program(p, assignment) for p in programs)

    def evaluate_union_diagnostic(
        self,
        programs: List[Program],
        assignment: Dict[str, AssignmentStatus],
        early_stop: bool = True,
    ) -> Tuple[bool, int, float]:
        """Evaluates union feasibility returning (is_feasible, candidates_evaluated, total_time_ms)."""
        t0 = time.perf_counter()
        candidates_evaluated = 0
        is_feasible = False
        valid_programs = [p for p in programs if p.status == ProgramStatus.VALID]
        for prog in valid_programs:
            candidates_evaluated += 1
            if self.evaluate_single_program(prog, assignment):
                is_feasible = True
                if early_stop:
                    break
        total_time_ms = (time.perf_counter() - t0) * 1000.0
        return is_feasible, candidates_evaluated, total_time_ms

    def _postorder_traversal(self) -> List[str]:
        """Returns node IDs in post-order (leaves before parents)."""
        order = []
        visited = set()

        def dfs(node_id: str) -> None:
            visited.add(node_id)
            node = self.taxonomy.nodes[node_id]
            for child in sorted(node.children):
                if child in self.taxonomy.nodes and child not in visited:
                    dfs(child)
            order.append(node_id)

        if self.taxonomy.root_id and self.taxonomy.root_id in self.taxonomy.nodes:
            dfs(self.taxonomy.root_id)
        return order


def get_constraint_subtree_signature(
    node_id: str,
    program: Program,
    taxonomy: Taxonomy,
    max_length: int,
    _cache: Optional[Dict[Any, Any]] = None,
) -> Tuple:
    """Computes canonical constraint subtree signature at node_id for program.

    Signature includes:
    1. Taxonomy node identifier (fixed tree)
    2. Normalized local bounds at node_id across antecedent, consequent, and union scopes
    3. Tuple of canonical child signatures in sorted order
    """
    prog_key = getattr(program, "program_id", str(id(program)))
    cache_key = (node_id, prog_key)
    if _cache is not None and cache_key in _cache:
        return _cache[cache_key]

    node = taxonomy.nodes[node_id]

    # Extract atoms targeting this node
    ante_l, ante_u = 0, max_length
    cons_l, cons_u = 0, max_length
    union_l, union_u = 0, max_length

    if program.status == ProgramStatus.VALID:
        for atom in program.atoms:
            if atom.node_id == node_id:
                if atom.scope == Scope.ANTECEDENT:
                    ante_l = max(ante_l, atom.lower)
                    ante_u = min(ante_u, atom.upper)
                elif atom.scope == Scope.CONSEQUENT:
                    cons_l = max(cons_l, atom.lower)
                    cons_u = min(cons_u, atom.upper)
                elif atom.scope == Scope.UNION:
                    union_l = max(union_l, atom.lower)
                    union_u = min(union_u, atom.upper)

    local_bounds = (ante_l, ante_u, cons_l, cons_u, union_l, union_u)

    # Recursively obtain child signatures
    child_sigs = []
    for child_id in sorted(node.children):
        if child_id in taxonomy.nodes:
            child_sigs.append(
                get_constraint_subtree_signature(child_id, program, taxonomy, max_length, _cache)
            )

    sig = (node_id, local_bounds, tuple(child_sigs))
    if _cache is not None:
        _cache[cache_key] = sig
    return sig


def compute_sharing_metrics(
    programs: List[Program],
    taxonomy: Taxonomy,
    max_length: int,
) -> Dict[str, Any]:
    """Analyzes exact constraint subtree sharing potential across M candidate programs.

    Returns:
        - M: number of valid programs
        - tree_size: total nodes in taxonomy |T|
        - total_subproblems: M * |T|
        - distinct_signatures_K: count of unique subtree signatures
        - sharing_ratio: K / (M * |T|)
        - reuse_potential: 1.0 - K / (M * |T|)
    """
    valid_programs = [p for p in programs if p.status == ProgramStatus.VALID]
    M = len(valid_programs)
    tree_size = len(taxonomy.nodes)
    total_subproblems = M * tree_size

    if total_subproblems == 0:
        return {
            "M": M,
            "tree_size": tree_size,
            "total_subproblems": 0,
            "distinct_signatures_K": 0,
            "sharing_ratio": 1.0,
            "reuse_potential": 0.0,
        }

    all_signatures = set()
    for prog in valid_programs:
        prog_cache: Dict[str, Any] = {}
        for node_id in taxonomy.nodes:
            sig = get_constraint_subtree_signature(
                node_id, prog, taxonomy, max_length, _cache=prog_cache
            )
            all_signatures.add(sig)

    K = len(all_signatures)
    sharing_ratio = K / total_subproblems
    reuse_potential = 1.0 - sharing_ratio

    return {
        "M": M,
        "tree_size": tree_size,
        "total_subproblems": total_subproblems,
        "distinct_signatures_K": K,
        "sharing_ratio": round(sharing_ratio, 4),
        "reuse_potential": round(reuse_potential, 4),
    }


def demonstrate_union_counterexample() -> Dict[str, Any]:
    """Reproduces the valid ARM counterexample proving the union of 2 programs is not 6-bound.

    Uses a 4-leaf taxonomy under max_length L=4:
    - Program 1: count(A, root)==3, count(B, root)==1 -> count pair {(3, 1)} (4 valid ARM rules)
    - Program 2: count(A, root)==1, count(B, root)==3 -> count pair {(1, 3)} (4 valid ARM rules)
    - Exact Union: count pairs {(3, 1), (1, 3)} (8 valid ARM rules)
    - 6-bound bounding box: 1 <= a <= 3, 1 <= b <= 3, a + b == 4
      Contains {(3, 1), (2, 2), (1, 3)}.
    - Spurious point: (2, 2) is a valid ARM rule (|A|=2, |C|=2, |A|+|C|=4 <= 4),
      satisfies the 6-bound summary, but satisfies neither Program 1 nor Program 2.
    """
    s1 = {(3, 1)}
    s2 = {(1, 3)}
    s_union = s1.union(s2)

    min_a = min(p[0] for p in s_union)
    max_a = max(p[0] for p in s_union)
    min_b = min(p[1] for p in s_union)
    max_b = max(p[1] for p in s_union)
    min_s = min(p[0] + p[1] for p in s_union)
    max_s = max(p[0] + p[1] for p in s_union)

    box_points = {
        (a, b)
        for a in range(min_a, max_a + 1)
        for b in range(min_b, max_b + 1)
        if min_s <= a + b <= max_s
    }
    spurious = box_points - s_union

    return {
        "program_1_points": s1,
        "program_2_points": s2,
        "true_union_points": s_union,
        "bounding_box_6": (min_a, max_a, min_b, max_b, min_s, max_s),
        "box_points": box_points,
        "spurious_false_positives": spurious,
        "is_exact": len(spurious) == 0,
    }


def normalize_program_constraints(
    program: Program, max_length: int
) -> Optional[Tuple[Tuple[str, str, int, int], ...]]:
    """Extracts normalized canonical constraint profile for a valid program.

    Intersects bounds if multiple atoms target the same (node_id, scope).
    Returns None if contradictory (lower > upper).
    """
    if program.status != ProgramStatus.VALID:
        return None

    node_scope_bounds: Dict[Tuple[str, str], Tuple[int, int]] = {}
    for atom in program.atoms:
        key = (atom.node_id, atom.scope.value)
        curr_l, curr_u = node_scope_bounds.get(key, (0, max_length))
        new_l = max(curr_l, atom.lower)
        new_u = min(curr_u, atom.upper)
        if new_l > new_u:
            return None
        node_scope_bounds[key] = (new_l, new_u)

    return tuple(sorted((nid, sc, l, u) for (nid, sc), (l, u) in node_scope_bounds.items()))


def program_constraint_dominates(
    p_wider: Tuple[Tuple[str, str, int, int], ...],
    p_narrower: Tuple[Tuple[str, str, int, int], ...],
) -> bool:
    """Checks whether p_wider dominates p_narrower for union feasibility.

    Semantics: p_wider dominates p_narrower if every rule satisfying p_narrower
    also satisfies p_wider (p_narrower => p_wider).
    Under union feasibility OR_{p} feasible(p), feasible(p_narrower) => feasible(p_wider),
    so feasible(p_wider) OR feasible(p_narrower) == feasible(p_wider).
    Hence p_narrower is redundant in union pruning.

    Condition:
    Every constraint in p_wider on (node, scope) with interval [lw, uw]
    must be matched by a constraint in p_narrower with interval [ln, un] such that
    lw <= ln and un <= uw ([ln, un] is a subset of [lw, uw]).
    p_narrower may contain additional constraints not present in p_wider
    (which only restrict it further).
    """
    dict_narrower = {(nid, sc): (l, u) for nid, sc, l, u in p_narrower}
    for nid, sc, lw, uw in p_wider:
        if (nid, sc) not in dict_narrower:
            return False
        ln, un = dict_narrower[(nid, sc)]
        if not (lw <= ln and un <= uw):
            return False
    return True


def reduce_candidate_programs(
    programs: List[Program],
    taxonomy: Taxonomy,
    max_length: int,
) -> Tuple[List[Program], Dict[str, Any]]:
    """Performs candidate deduplication and interval dominance reduction for union pruning.

    Returns:
        (pruned_programs, metadata)
    """
    valid_programs = [p for p in programs if p.status == ProgramStatus.VALID]
    M_raw = len(valid_programs)
    q_raw = sum(len(p.atoms) for p in valid_programs)

    # Step 1: Deduplication
    profile_to_programs: Dict[Tuple, List[Program]] = {}
    unsat_programs: List[Program] = []

    for prog in valid_programs:
        profile = normalize_program_constraints(prog, max_length)
        if profile is None:
            unsat_programs.append(prog)
            continue
        profile_to_programs.setdefault(profile, []).append(prog)

    unique_profiles = list(profile_to_programs.keys())
    unique_programs = [profile_to_programs[prof][0] for prof in unique_profiles]
    M_unique = len(unique_programs)
    q_unique = sum(len(prof) for prof in unique_profiles)

    # Step 2: Dominance Pruning
    eliminated_indices = set()
    for i, prof_i in enumerate(unique_profiles):
        for j, prof_j in enumerate(unique_profiles):
            if i == j or j in eliminated_indices:
                continue
            if program_constraint_dominates(prof_j, prof_i):
                if program_constraint_dominates(prof_i, prof_j):
                    if i > j:
                        eliminated_indices.add(i)
                        break
                else:
                    eliminated_indices.add(i)
                    break

    pruned_programs = [prog for idx, prog in enumerate(unique_programs) if idx not in eliminated_indices]
    pruned_profiles = [prof for idx, prof in enumerate(unique_profiles) if idx not in eliminated_indices]
    M_after_dominance = len(pruned_programs)
    q_pruned = sum(len(prof) for prof in pruned_profiles)

    metadata = {
        "M_raw": M_raw,
        "M_unique": M_unique,
        "M_after_dominance": M_after_dominance,
        "q_raw": q_raw,
        "q_unique": q_unique,
        "q_pruned": q_pruned,
        "duplicates_removed": M_raw - M_unique,
        "dominated_removed": M_unique - M_after_dominance,
        "unique_programs": unique_programs,
        "pruned_programs": pruned_programs,
        "unsat_programs_count": len(unsat_programs),
    }
    return pruned_programs, metadata


def evaluate_union_sharing_diagnostic(
    propagator: CompactBoundsPropagator,
    programs: List[Program],
    assignment: Dict[str, AssignmentStatus],
    early_stop: bool = True,
) -> Dict[str, Any]:
    """Diagnostic harness tracking raw subtree visits vs unique signatures per query.

    Evaluated strictly before early exit on this specific prefix assignment (R3 requirement).
    Measurement overhead is isolated to diagnostic runs.
    """
    valid_programs = [p for p in programs if p.status == ProgramStatus.VALID]
    raw_subtree_visits = 0
    unique_signatures_evaluated: Set[Tuple] = set()
    candidates_evaluated = 0
    is_feasible = False

    prog_cache: Dict[str, Any] = {}
    for prog in valid_programs:
        candidates_evaluated += 1
        feasible_this = True
        
        # Track bottom-up node evaluations
        node_atoms: Dict[str, List] = {}
        for atom in prog.atoms:
            node_atoms.setdefault(atom.node_id, []).append(atom)

        boxes: Dict[str, Box6] = {}
        for node_id in propagator._postorder_traversal():
            raw_subtree_visits += 1
            sig = get_constraint_subtree_signature(
                node_id, prog, propagator.taxonomy, propagator.max_length, _cache=prog_cache
            )
            unique_signatures_evaluated.add((node_id, sig))

            node = propagator.taxonomy.nodes[node_id]
            if node.is_leaf:
                st = assignment.get(node_id, AssignmentStatus.FREE)
                if st == AssignmentStatus.ANTECEDENT:
                    base = Box6(1, 1, 0, 0, 1, 1)
                elif st == AssignmentStatus.CONSEQUENT:
                    base = Box6(0, 0, 1, 1, 1, 1)
                elif st == AssignmentStatus.ABSENT:
                    base = Box6(0, 0, 0, 0, 0, 0)
                else:
                    base = Box6(0, 1, 0, 1, 0, 1)
            else:
                children = [c for c in node.children if c in propagator.taxonomy.nodes]
                sum_la = sum(boxes[c].la for c in children)
                sum_ua = sum(boxes[c].ua for c in children)
                sum_lb = sum(boxes[c].lb for c in children)
                sum_ub = sum(boxes[c].ub for c in children)
                sum_ls = sum(boxes[c].ls for c in children)
                sum_us = sum(boxes[c].us for c in children)
                base = Box6(sum_la, sum_ua, sum_lb, sum_ub, sum_ls, sum_us)

            curr_box = base.normalize()
            if node_id in node_atoms:
                for atom in node_atoms[node_id]:
                    if atom.scope == Scope.ANTECEDENT:
                        abox = Box6(atom.lower, atom.upper, 0, propagator.max_length, 0, propagator.max_length)
                    elif atom.scope == Scope.CONSEQUENT:
                        abox = Box6(0, propagator.max_length, atom.lower, atom.upper, 0, propagator.max_length)
                    elif atom.scope == Scope.UNION:
                        abox = Box6(0, propagator.max_length, 0, propagator.max_length, atom.lower, atom.upper)
                    else:
                        feasible_this = False
                        break
                    curr_box = curr_box.intersect(abox)
                    if curr_box.is_empty():
                        feasible_this = False
                        break

            if not feasible_this or curr_box.is_empty():
                feasible_this = False
                break
            boxes[node_id] = curr_box

        if feasible_this:
            root_id = propagator.taxonomy.root_id
            if root_id and root_id in boxes:
                final_b = boxes[root_id].intersect(
                    Box6(1, propagator.max_length, 1, propagator.max_length, 2, propagator.max_length)
                )
                feasible_this = not final_b.is_empty()
            else:
                feasible_this = False

        if feasible_this:
            is_feasible = True
            if early_stop:
                break

    unique_visits = len(unique_signatures_evaluated)
    return {
        "is_feasible": is_feasible,
        "candidates_evaluated": candidates_evaluated,
        "raw_subtree_visits": raw_subtree_visits,
        "unique_subtree_visits": unique_visits,
        "sharing_ratio": (unique_visits / raw_subtree_visits) if raw_subtree_visits > 0 else 1.0,
        "reuse_potential": (1.0 - (unique_visits / raw_subtree_visits)) if raw_subtree_visits > 0 else 0.0,
    }

