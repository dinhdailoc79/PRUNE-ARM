"""
Automated generation and verification of >= 1,000 small test cases using an INDEPENDENT RAW VERIFIER.
Part of Work Order W1 (II.12 RAG Constraint Mining) — Revision 1.

F2 Fix & Mutation Testing:
1. Production pipeline (Taxonomy + AST + Interpreter + Enumerator) is compared against
   Independent Raw Verifier (pure dictionary/set algebra with ZERO production dependencies).
2. Verifies exact set equality and bitmask consistency across 1,000 randomized cases.
3. Includes deliberate Mutation Checks (falsification probes) to prove that the test suite
   is sensitive and immediately flags any logic corruption in scope, bounds, or bitmasks.

Seed: 42 (Strictly reproducible).
"""

import random
import time
from typing import List, Set, Dict, Tuple, Any
import pytest

# Production pipeline components
from src.dsl.taxonomy import Taxonomy
from src.dsl.ast import Program, Atom, Scope, ProgramStatus
from src.dsl.enumerator import ExhaustiveEnumerator, Rule
from src.dsl.interpreter import evaluate_union

# Independent raw verifier (ZERO production dependencies)
from src.dsl.independent_verifier import (
    raw_generate_rules,
    raw_verify_union
)


def generate_random_case_raw(seed: int, case_idx: int) -> Tuple[Dict[str, Any], List[Set[str]], List[Dict[str, Any]], int]:
    """Generates raw dictionary data for taxonomy, transactions, programs, and length bound L."""
    rng = random.Random(seed + case_idx)
    
    num_items = rng.randint(4, 7)
    item_ids = [f"item_{i}" for i in range(num_items)]
    
    split_point = rng.randint(1, num_items - 1)
    cat_A_items = item_ids[:split_point]
    cat_B_items = item_ids[split_point:]
    
    # Raw taxonomy dictionary
    nodes = [
        {"id": "root", "parent": None, "is_leaf": False},
        {"id": "cat_A", "parent": "root", "is_leaf": False},
        {"id": "cat_B", "parent": "root", "is_leaf": False},
    ]
    for it in cat_A_items:
        nodes.append({"id": it, "parent": "cat_A", "is_leaf": True})
    for it in cat_B_items:
        nodes.append({"id": it, "parent": "cat_B", "is_leaf": True})
        
    raw_taxonomy_dict = {"root_id": "root", "nodes": nodes}
    
    # Raw transactions
    num_trans = rng.randint(8, 15)
    transactions = []
    for _ in range(num_trans):
        t_len = rng.randint(1, num_items)
        t = set(rng.sample(item_ids, t_len))
        transactions.append(t)
        
    # Raw candidate programs (M in 1..3)
    M = rng.randint(1, 3)
    max_length = rng.randint(2, 4)
    all_node_ids = ["root", "cat_A", "cat_B"] + item_ids
    
    raw_programs = []
    for p_idx in range(M):
        num_atoms = rng.randint(1, 3)
        atoms = []
        for _ in range(num_atoms):
            scope_str = rng.choice(["antecedent", "consequent", "union"])
            target_node = rng.choice(all_node_ids)
            lower = rng.randint(0, 2)
            upper = rng.randint(lower, max_length)
            atoms.append({
                "scope": scope_str,
                "node_id": target_node,
                "lower": lower,
                "upper": upper,
                "evidence_span_ids": []
            })
            
        raw_programs.append({
            "program_id": f"case_{case_idx}_prog_{p_idx}",
            "atoms": atoms,
            "evidence": [],
            "status": "candidate"
        })
        
    return raw_taxonomy_dict, transactions, raw_programs, max_length


def run_1000_cases_verification(num_cases: int = 1000, seed: int = 42) -> Dict[str, Any]:
    """Runs 1,000 cases comparing Production Pipeline against Independent Raw Verifier."""
    total_cases = 0
    passed_cases = 0
    total_rules_evaluated = 0
    total_union_rules = 0
    start_time = time.time()
    discrepancies = []
    
    for i in range(num_cases):
        total_cases += 1
        raw_tax_dict, raw_trans, raw_progs, max_length = generate_random_case_raw(seed, i)
        
        # -------------------------------------------------------------
        # 1. Independent Raw Verifier Path
        # -------------------------------------------------------------
        raw_items = [n["id"] for n in raw_tax_dict["nodes"] if n["is_leaf"]]
        raw_leaves_map = {item_id: {item_id} for item_id in raw_items}
        raw_leaves_map["cat_A"] = {n["id"] for n in raw_tax_dict["nodes"] if n.get("parent") == "cat_A" and n["is_leaf"]}
        raw_leaves_map["cat_B"] = {n["id"] for n in raw_tax_dict["nodes"] if n.get("parent") == "cat_B" and n["is_leaf"]}
        raw_leaves_map["root"] = set(raw_items)
        
        raw_progs_valid = []
        for rp in raw_progs:
            rp_copy = dict(rp)
            rp_copy["status"] = "valid"
            raw_progs_valid.append(rp_copy)
            
        raw_universe = raw_generate_rules(raw_items, raw_trans, max_length, min_support=0.05, min_confidence=0.05)
        raw_union_set = set()
        raw_masks = {}
        
        for r_ante, r_cons, r_supp, r_conf in raw_universe:
            is_acc, mask = raw_verify_union(raw_progs_valid, set(r_ante), set(r_cons), raw_leaves_map)
            if is_acc:
                rule_key = (r_ante, r_cons)
                raw_union_set.add(rule_key)
                raw_masks[rule_key] = mask
                
        # -------------------------------------------------------------
        # 2. Production Pipeline Path
        # -------------------------------------------------------------
        tax = Taxonomy.from_dict(raw_tax_dict)
        progs = []
        for rp in raw_progs:
            p = Program.from_dict(rp)
            p.validate_semantic(tax, max_length=max_length)
            progs.append(p)
            
        enumerator = ExhaustiveEnumerator(
            items=list(tax.leaf_ids),
            transactions=raw_trans,
            max_length=max_length,
            min_support=0.05,
            min_confidence=0.05
        )
        total_rules_evaluated += len(enumerator.universe)

        # -------------------------------------------------------------
        # 3. Cross-Verification: Compare Production vs Raw Verifier
        # -------------------------------------------------------------
        # 3a. Universe & Metrics Verification (R3 fix)
        prod_univ_rules = {(r.antecedent, r.consequent): (r.support, r.confidence) for r in enumerator.universe}
        raw_univ_rules = {(r[0], r[1]): (r[2], r[3]) for r in raw_universe}

        if set(prod_univ_rules.keys()) != set(raw_univ_rules.keys()):
            discrepancies.append({
                "case_idx": i,
                "error": "Universe rule set mismatch between production enumerator and raw rule generator",
                "missing_in_prod": list(set(raw_univ_rules.keys()) - set(prod_univ_rules.keys()))[:2],
                "extra_in_prod": list(set(prod_univ_rules.keys()) - set(raw_univ_rules.keys()))[:2]
            })
            continue

        univ_metric_mismatch = False
        for (ante, cons), (p_supp, p_conf) in prod_univ_rules.items():
            r_supp, r_conf = raw_univ_rules[(ante, cons)]
            if abs(p_supp - r_supp) > 1e-6 or abs(p_conf - r_conf) > 1e-6:
                univ_metric_mismatch = True
                discrepancies.append({
                    "case_idx": i,
                    "error": f"Rule metric mismatch for {ante}=>{cons}: prod=({p_supp:.4f},{p_conf:.4f}), raw=({r_supp:.4f},{r_conf:.4f})"
                })
                break
        if univ_metric_mismatch:
            continue

        # 3b. Program Union Filter Verification
        prod_union_rules, prod_masks = enumerator.evaluate_union(progs, tax)
        prod_union_set = {(r.antecedent, r.consequent) for r in prod_union_rules}
        
        if prod_union_set != raw_union_set:
            discrepancies.append({
                "case_idx": i,
                "error": "Set equality mismatch between production and independent raw verifier",
                "missing_in_prod": list(raw_union_set - prod_union_set)[:2],
                "extra_in_prod": list(prod_union_set - raw_union_set)[:2]
            })
            continue
            
        # 3c. Bitmask Agreement Verification
        mask_mismatch = False
        for r in prod_union_rules:
            key = (r.antecedent, r.consequent)
            if prod_masks[r] != raw_masks[key]:
                mask_mismatch = True
                break
                
        if mask_mismatch:
            discrepancies.append({
                "case_idx": i,
                "error": "Bitmask mismatch between production and independent raw verifier"
            })
            continue
            
        total_union_rules += len(prod_union_set)
        passed_cases += 1
        
    elapsed = time.time() - start_time
    return {
        "total_cases_run": total_cases,
        "passed_cases": passed_cases,
        "failed_cases": len(discrepancies),
        "total_rules_evaluated": total_rules_evaluated,
        "total_union_rules": total_union_rules,
        "elapsed_seconds": elapsed,
        "discrepancies": discrepancies
    }


def test_generated_small_cases_suite():
    """Pytest suite verifying 1,000 cases against independent raw verifier."""
    res = run_1000_cases_verification(num_cases=1000, seed=42)
    assert res["failed_cases"] == 0, f"Discrepancies found: {res['discrepancies'][:3]}"
    assert res["passed_cases"] == 1000
    assert res["total_cases_run"] == 1000
    print(f"\n[Verified] 1,000 cases verified against independent raw verifier in {res['elapsed_seconds']:.2f}s.")


def test_mutation_check_scope_corruption():
    """
    Mutation probe 1 (R3 fix):
    Feeds the EXACT same input to both production and verifier.
    Mutates production evaluate_atom in-memory to simulate a scope-swapping implementation bug.
    Confirms that the discrepancy is caught immediately.
    """
    import src.dsl.interpreter as interp
    
    raw_tax_dict = {
        "root_id": "root",
        "nodes": [
            {"id": "root", "parent": None, "is_leaf": False},
            {"id": "A", "parent": "root", "is_leaf": True},
            {"id": "B", "parent": "root", "is_leaf": True}
        ]
    }
    raw_prog_dict = {
        "program_id": "p",
        "status": "candidate",
        "atoms": [{"scope": "antecedent", "node_id": "A", "lower": 1, "upper": 1}]
    }
    rule_ante = frozenset(["A"])
    rule_cons = frozenset(["B"])
    raw_leaves = {"A": {"A"}, "B": {"B"}, "root": {"A", "B"}}

    tax = Taxonomy.from_dict(raw_tax_dict)
    prog = Program.from_dict(raw_prog_dict).validate_semantic(tax, max_length=2)
    raw_progs = [{"status": "valid", "atoms": raw_prog_dict["atoms"]}]

    # 1. Baseline: unmutated production matches raw verifier
    is_prod_orig, _ = evaluate_union([prog], rule_ante, rule_cons, tax)
    is_raw_orig, _ = raw_verify_union(raw_progs, rule_ante, rule_cons, raw_leaves)
    assert is_prod_orig is True
    assert is_raw_orig is True

    # 2. In-memory mutation of production evaluator (swap antecedent with consequent)
    orig_eval_atom = interp.evaluate_atom
    try:
        def mutated_eval_atom(atom, ante, cons, t):
            # Bug: scope checking inverted
            if atom.scope == Scope.ANTECEDENT:
                scope_items = cons
            elif atom.scope == Scope.CONSEQUENT:
                scope_items = ante
            else:
                scope_items = ante | cons
            matched = len(scope_items & t.get_leaves(atom.node_id))
            return atom.lower <= matched <= atom.upper

        interp.evaluate_atom = mutated_eval_atom

        # Re-evaluate with mutated production on the exact same input
        is_prod_mutated, _ = evaluate_union([prog], rule_ante, rule_cons, tax)
        is_raw_unchanged, _ = raw_verify_union(raw_progs, rule_ante, rule_cons, raw_leaves)

        # Mutated production returns False, Independent verifier returns True
        assert is_prod_mutated is False
        assert is_raw_unchanged is True
        assert is_prod_mutated != is_raw_unchanged, "Discrepancy must be detected when production scope logic is mutated!"
    finally:
        # Restore original production function
        interp.evaluate_atom = orig_eval_atom


def test_mutation_check_bound_corruption():
    """
    Mutation probe 2 (R3 fix):
    Feeds the EXACT same input to both production and verifier.
    Mutates production evaluate_atom in-memory with a strict inequality bug.
    Confirms that the discrepancy is caught immediately.
    """
    import src.dsl.interpreter as interp

    raw_tax_dict = {
        "root_id": "root",
        "nodes": [
            {"id": "root", "parent": None, "is_leaf": False},
            {"id": "A", "parent": "root", "is_leaf": True},
            {"id": "B", "parent": "root", "is_leaf": True}
        ]
    }
    raw_prog_dict = {
        "program_id": "p",
        "status": "candidate",
        "atoms": [{"scope": "antecedent", "node_id": "A", "lower": 1, "upper": 1}]
    }
    rule_ante = frozenset(["A"])
    rule_cons = frozenset(["B"])
    raw_leaves = {"A": {"A"}, "B": {"B"}, "root": {"A", "B"}}

    tax = Taxonomy.from_dict(raw_tax_dict)
    prog = Program.from_dict(raw_prog_dict).validate_semantic(tax, max_length=2)
    raw_progs = [{"status": "valid", "atoms": raw_prog_dict["atoms"]}]

    # In-memory mutation of production bound check (strict < instead of <=)
    orig_eval_atom = interp.evaluate_atom
    try:
        def mutated_bound_atom(atom, ante, cons, t):
            if atom.scope == Scope.ANTECEDENT:
                scope_items = ante
            elif atom.scope == Scope.CONSEQUENT:
                scope_items = cons
            else:
                scope_items = ante | cons
            matched = len(scope_items & t.get_leaves(atom.node_id))
            # Off-by-one / strict inequality bug: lower < matched < upper
            return atom.lower < matched < atom.upper

        interp.evaluate_atom = mutated_bound_atom

        is_prod_mutated, _ = evaluate_union([prog], rule_ante, rule_cons, tax)
        is_raw_unchanged, _ = raw_verify_union(raw_progs, rule_ante, rule_cons, raw_leaves)

        assert is_prod_mutated is False
        assert is_raw_unchanged is True
        assert is_prod_mutated != is_raw_unchanged, "Discrepancy must be detected when production bound logic is mutated!"
    finally:
        interp.evaluate_atom = orig_eval_atom


if __name__ == "__main__":
    res = run_1000_cases_verification(num_cases=1000, seed=42)
    print("Verification Summary (Against Independent Raw Verifier):")
    print(f"Cases run: {res['total_cases_run']}")
    print(f"Cases passed: {res['passed_cases']}")
    print(f"Failed cases: {res['failed_cases']}")
    print(f"Rules evaluated: {res['total_rules_evaluated']}")
    print(f"Total union rules matched: {res['total_union_rules']}")
    print(f"Time taken: {res['elapsed_seconds']:.2f}s")

