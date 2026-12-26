"""
Independent Exhaustive Enumerator for small item universes (|I| <= 8).
Part of Work Order W1 (II.12 RAG Constraint Mining).

Serves as the ground truth / golden oracle for verifying all constraint mining logic.
"""

from typing import Set, List, Tuple, Dict, Any, Optional
from itertools import combinations
from dataclasses import dataclass
from src.dsl.ast import Program
from src.dsl.taxonomy import Taxonomy
from src.dsl.interpreter import evaluate_program, evaluate_union
from src.dsl.metrics import compute_rule_metrics


@dataclass(frozen=True)
class Rule:
    antecedent: Tuple[str, ...]
    consequent: Tuple[str, ...]
    support: float
    confidence: float
    lift: float

    @property
    def A_set(self) -> Set[str]:
        return set(self.antecedent)

    @property
    def B_set(self) -> Set[str]:
        return set(self.consequent)

    @property
    def length(self) -> int:
        return len(self.antecedent) + len(self.consequent)

    def __repr__(self) -> str:
        ante_str = ", ".join(self.antecedent)
        cons_str = ", ".join(self.consequent)
        return f"{{{ante_str}}} => {{{cons_str}}} (supp={self.support:.3f}, conf={self.confidence:.3f})"


class ExhaustiveEnumerator:
    """
    Exhaustive brute-force generator for small item universes.
    Strictly independent of FP-growth or any heuristic algorithm.
    """

    def __init__(
        self,
        items: List[str],
        transactions: List[Set[str]],
        max_length: int = 5,
        min_support: float = 0.0,
        min_confidence: float = 0.0
    ):
        if len(items) > 12:
            raise ValueError(f"ExhaustiveEnumerator is intended for small universes (|I| <= 12), got {len(items)}")
        self.items = sorted(list(set(items)))
        self.transactions = transactions
        self.max_length = max_length
        self.min_support = min_support
        self.min_confidence = min_confidence

        # Precompute the complete reference universe U(D, theta)
        self.universe: List[Rule] = self._generate_universe()

    def _generate_universe(self) -> List[Rule]:
        """
        Generates all non-empty disjoint pairs (A, B) such that
        |A union B| <= max_length, supp(A union B) >= min_support, conf(r) >= min_confidence.
        """
        valid_rules = []
        n_items = len(self.items)

        # Iterate over all possible rule lengths k from 2 to max_length
        for k in range(2, min(self.max_length, n_items) + 1):
            # Choose k distinct items
            for item_subset in combinations(self.items, k):
                item_set = set(item_subset)
                
                # Split item_set into non-empty disjoint (A, B)
                # Size of A can be from 1 to k - 1
                for len_A in range(1, k):
                    for A_tuple in combinations(item_subset, len_A):
                        A_set = set(A_tuple)
                        B_set = item_set - A_set
                        
                        supp, conf, lift = compute_rule_metrics(A_set, B_set, self.transactions)
                        
                        if supp >= self.min_support and conf >= self.min_confidence:
                            rule = Rule(
                                antecedent=tuple(sorted(A_set)),
                                consequent=tuple(sorted(B_set)),
                                support=supp,
                                confidence=conf,
                                lift=lift
                            )
                            valid_rules.append(rule)
                            
        return valid_rules

    def evaluate_program(self, program: Program, taxonomy: Taxonomy) -> List[Rule]:
        """Returns the exact set R(P) of rules in U satisfying program P."""
        accepted = []
        for r in self.universe:
            if evaluate_program(program, r.A_set, r.B_set, taxonomy):
                accepted.append(r)
        return accepted

    def evaluate_union(
        self, 
        programs: List[Program], 
        taxonomy: Taxonomy
    ) -> Tuple[List[Rule], Dict[Rule, int]]:
        """
        Returns:
            (accepted_rules, rule_to_bitmask_map)
            accepted_rules: Exact union S = Union_j R(P_j)
        """
        accepted_rules = []
        rule_bitmasks = {}

        for r in self.universe:
            is_acc, mask = evaluate_union(programs, r.A_set, r.B_set, taxonomy)
            if is_acc:
                accepted_rules.append(r)
                rule_bitmasks[r] = mask

        return accepted_rules, rule_bitmasks
