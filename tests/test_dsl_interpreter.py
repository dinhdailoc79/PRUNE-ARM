"""
Unit tests for the Minimal Constraint DSL Interpreter and AST validation.
Covers all counterexamples mandated in Section 6 of 01_METHOD_SPEC.md.
Part of Work Order W1 (II.12 RAG Constraint Mining) — Revision 1.
"""

import pytest
from src.dsl.ast import Program, Atom, Scope, ProgramStatus, EvidenceSpan
from src.dsl.interpreter import evaluate_atom, evaluate_program, evaluate_union
from src.dsl.taxonomy import Taxonomy
from src.dsl.enumerator import ExhaustiveEnumerator
from tests.fixtures.counterexamples import (
    get_base_taxonomy,
    FIX_1_PROGRAM,
    FIX_2_PROGRAM,
    FIX_3_REQUIRES_ANY,
    FIX_3_REQUIRES_ALL,
    FIX_4_NESTED,
    FIX_5_DISJOINT_EXCEEDING_L,
    FIX_6_SAME_ITEM_BOTH_SIDES,
    FIX_7_CONTRADICTION,
    FIX_9_UNKNOWN_ID,
    FIX_10_PROG_A,
    FIX_10_PROG_B,
    FIX_11_PROG_1,
    FIX_11_PROG_2,
    FIX_12_MISSING_EVIDENCE
)


@pytest.fixture
def tax():
    return get_base_taxonomy()


# =============================================================================
# Probes from Codex Review (F1 & F3)
# =============================================================================

def test_probe_1_invalid_scope_retains_parse_error(tax):
    """F1 Probe: Invalid scope must produce PARSE_ERROR and NEVER become VALID."""
    data = {
        "program_id": "bad_scope",
        "atoms": [{"scope": "not_a_scope", "node_id": "item_ham", "lower": 1, "upper": 1}]
    }
    prog = Program.from_dict(data)
    assert prog.status == ProgramStatus.PARSE_ERROR
    
    # validate_semantic must NOT overwrite error status to VALID
    prog.validate_semantic(tax, max_length=2)
    assert prog.status == ProgramStatus.PARSE_ERROR
    assert evaluate_program(prog, {"item_ham"}, {"item_cheese"}, tax) is False


def test_probe_2_missing_atoms_field(tax):
    """F3 Probe: Missing atoms field must result in PARSE_ERROR."""
    data = {"program_id": "no_atoms"}
    prog = Program.from_dict(data)
    assert prog.status == ProgramStatus.PARSE_ERROR
    prog.validate_semantic(tax, max_length=2)
    assert prog.status == ProgramStatus.PARSE_ERROR


def test_probe_3_empty_atoms_list(tax):
    """F3 Probe: Empty atoms list must result in PARSE_ERROR."""
    data = {"program_id": "empty_atoms", "atoms": []}
    prog = Program.from_dict(data)
    assert prog.status == ProgramStatus.PARSE_ERROR
    prog.validate_semantic(tax, max_length=2)
    assert prog.status == ProgramStatus.PARSE_ERROR


def test_probe_4_float_bound(tax):
    """F3 Probe: lower=0.5 (float) must be rejected as PARSE_ERROR."""
    data = {
        "program_id": "float_bound",
        "atoms": [{"scope": "antecedent", "node_id": "item_ham", "lower": 0.5, "upper": 1}]
    }
    prog = Program.from_dict(data)
    assert prog.status == ProgramStatus.PARSE_ERROR


def test_probe_5_bool_bound(tax):
    """F3 Probe: lower=True (bool) must be rejected as PARSE_ERROR (not treated as int 1)."""
    data = {
        "program_id": "bool_bound",
        "atoms": [{"scope": "antecedent", "node_id": "item_ham", "lower": True, "upper": 1}]
    }
    prog = Program.from_dict(data)
    assert prog.status == ProgramStatus.PARSE_ERROR


def test_probe_6_empty_evidence_span(tax):
    """F3 Probe: Evidence span with start == end must be rejected."""
    data = {
        "program_id": "empty_span",
        "atoms": [{"scope": "antecedent", "node_id": "item_ham", "lower": 1, "upper": 1, "evidence_span_ids": ["s1"]}],
        "evidence": [{"doc_id": "d1", "version": "v1", "start": 10, "end": 10, "span_id": "s1"}]
    }
    prog = Program.from_dict(data)
    assert prog.status == ProgramStatus.PARSE_ERROR
    assert "start=" in prog.error_message


def test_probe_7_provenance_validation_modes(tax):
    """F3 Probe: Test clear separation between offline logical mode and provenance mode."""
    prog = Program(
        program_id="p_offline",
        atoms=[Atom(scope=Scope.ANTECEDENT, node_id="item_ham", lower=1, upper=1)],
        status=ProgramStatus.CANDIDATE
    )
    # Mode 1: Offline logical validation (require_provenance=False) -> VALID
    prog.validate_semantic(tax, max_length=5, require_provenance=False)
    assert prog.status == ProgramStatus.VALID

    # Mode 2: RAG provenance validation (require_provenance=True) -> INSUFFICIENT_EVIDENCE
    prog_rag = Program(
        program_id="p_rag",
        atoms=[Atom(scope=Scope.ANTECEDENT, node_id="item_ham", lower=1, upper=1)],
        status=ProgramStatus.CANDIDATE
    )
    prog_rag.validate_semantic(tax, max_length=5, require_provenance=True)
    assert prog_rag.status == ProgramStatus.INSUFFICIENT_EVIDENCE


# =============================================================================
# Counterexamples from Section 6 of Method Spec
# =============================================================================

def test_fixture_1_exact_matching_vs_substring(tax):
    """Fixture 1: 'item_ham' must NOT match 'item_champagne' via substring."""
    prog = FIX_1_PROGRAM
    assert evaluate_program(prog, {"item_champagne"}, {"item_wine"}, tax) is False
    assert evaluate_program(prog, {"item_ham"}, {"item_wine"}, tax) is True


def test_fixture_2_negation_one_side(tax):
    """Fixture 2: Negation on one side (upper=0 on antecedent, lower=1 on consequent)."""
    prog = FIX_2_PROGRAM
    assert evaluate_program(prog, {"item_ham"}, {"item_wine"}, tax) is True
    assert evaluate_program(prog, {"item_wine"}, {"item_ham"}, tax) is False


def test_fixture_3_requires_any_vs_requires_all(tax):
    """Fixture 3: requires-any vs requires-all."""
    p_any = FIX_3_REQUIRES_ANY
    p_all = FIX_3_REQUIRES_ALL
    r_wine = ({"item_wine"}, {"item_cheese"})
    assert evaluate_program(p_any, r_wine[0], r_wine[1], tax) is True
    assert evaluate_program(p_all, r_wine[0], r_wine[1], tax) is False

    r_both = ({"item_wine", "item_beer"}, {"item_cheese"})
    assert evaluate_program(p_any, r_both[0], r_both[1], tax) is True
    assert evaluate_program(p_all, r_both[0], r_both[1], tax) is True


def test_fixture_4_nested_parent_child(tax):
    """Fixture 4: Nested constraints."""
    prog = FIX_4_NESTED
    assert evaluate_program(prog, {"item_ham", "item_cheese"}, {"item_wine"}, tax) is True
    assert evaluate_program(prog, {"item_ham"}, {"item_wine"}, tax) is True
    assert evaluate_program(prog, {"item_wine"}, {"item_beer"}, tax) is False


def test_fixture_5_disjoint_categories_exceeding_L(tax):
    """Fixture 5: Joint infeasibility."""
    prog = FIX_5_DISJOINT_EXCEEDING_L
    prog.validate_semantic(tax, max_length=3)
    assert prog.status == ProgramStatus.UNSATISFIABLE
    assert "Joint infeasibility" in prog.error_message


def test_fixture_6_same_item_demanded_both_sides(tax):
    """Fixture 6: Both antecedent and consequent demand item_cheese."""
    prog = FIX_6_SAME_ITEM_BOTH_SIDES
    prog.validate_semantic(tax, max_length=5)
    assert prog.status == ProgramStatus.UNSATISFIABLE
    assert "Disjointness contradiction" in prog.error_message


def test_fixture_7_lower_gt_upper(tax):
    """Fixture 7: Direct contradiction lower (3) > upper (1) -> UNSATISFIABLE."""
    data = {
        "program_id": "p_lower_gt_upper",
        "atoms": [{"scope": "union", "node_id": "item_ham", "lower": 3, "upper": 1}],
        "evidence": [{"doc_id": "doc1", "version": "v1", "start": 0, "end": 10}]
    }
    prog = Program.from_dict(data)
    assert prog.status == ProgramStatus.UNSATISFIABLE
    prog.validate_semantic(tax, max_length=5)
    assert prog.status == ProgramStatus.UNSATISFIABLE


def test_fixture_9_unknown_node_id(tax):
    """Fixture 9: Atom references unknown node_id -> PARSE_ERROR (identifier not in dictionary)."""
    prog = FIX_9_UNKNOWN_ID
    prog.validate_semantic(tax, max_length=5)
    assert prog.status == ProgramStatus.PARSE_ERROR
    assert "does not exist in taxonomy" in prog.error_message


def test_fixture_10_conflicting_programs_union_preserves_both(tax):
    """Fixture 10: Two conflicting programs; union preserves both."""
    prog_a = FIX_10_PROG_A
    prog_b = FIX_10_PROG_B
    r_ham = ({"item_ham"}, {"item_cheese"})
    r_wine = ({"item_wine"}, {"item_cheese"})

    assert evaluate_program(prog_a, r_ham[0], r_ham[1], tax) is True
    assert evaluate_program(prog_b, r_ham[0], r_ham[1], tax) is False
    assert evaluate_program(prog_a, r_wine[0], r_wine[1], tax) is False
    assert evaluate_program(prog_b, r_wine[0], r_wine[1], tax) is True

    acc_ham, mask_ham = evaluate_union([prog_a, prog_b], r_ham[0], r_ham[1], tax)
    assert acc_ham is True
    assert mask_ham == 1

    acc_wine, mask_wine = evaluate_union([prog_a, prog_b], r_wine[0], r_wine[1], tax)
    assert acc_wine is True
    assert mask_wine == 2


def test_fixture_11_mask_mixing_rejection(tax):
    """Fixture 11: Mask mixing between programs."""
    p1 = FIX_11_PROG_1
    p2 = FIX_11_PROG_2
    r_mixed = ({"item_ham"}, {"item_beer"})
    assert evaluate_program(p1, r_mixed[0], r_mixed[1], tax) is False
    assert evaluate_program(p2, r_mixed[0], r_mixed[1], tax) is False
    is_acc, mask = evaluate_union([p1, p2], r_mixed[0], r_mixed[1], tax)
    assert is_acc is False
    assert mask == 0


def test_fixture_12_missing_evidence(tax):
    """Fixture 12: Atom references non-existent evidence span_id -> INSUFFICIENT_EVIDENCE."""
    prog = FIX_12_MISSING_EVIDENCE
    prog.validate_semantic(tax, max_length=5, require_provenance=True)
    assert prog.status == ProgramStatus.INSUFFICIENT_EVIDENCE


def test_fixture_13_empty_union(tax):
    """Fixture 13: Empty union when candidate pool rejects all rules."""
    p_impossible = Program(
        program_id="p_empty",
        atoms=[Atom(scope=Scope.UNION, node_id="item_ham", lower=10, upper=10)],
        status=ProgramStatus.VALID
    )
    r1 = ({"item_ham"}, {"item_cheese"})
    is_acc, mask = evaluate_union([p_impossible], r1[0], r1[1], tax)
    assert is_acc is False
    assert mask == 0


def test_fixture_14_fallback_unconstrained(tax):
    """
    Fixture 14 (Specification example / deferred-to-W2):
    Demonstrates the fallback unconstrained policy when all candidates abstain or are unsatisfiable.
    Full execution pipeline integration is deferred to W2 when the miner is integrated.
    """
    candidates = [
        Program(program_id="p1", status=ProgramStatus.ABSTAIN),
        Program(program_id="p2", status=ProgramStatus.UNSATISFIABLE),
    ]
    def should_fallback_unconstrained(programs):
        return not any(p.status == ProgramStatus.VALID for p in programs)

    assert should_fallback_unconstrained(candidates) is True
    
    valid_prog = Program(
        program_id="p3", 
        atoms=[Atom(scope=Scope.ANTECEDENT, node_id="item_ham", lower=1, upper=1)], 
        status=ProgramStatus.VALID
    )
    assert should_fallback_unconstrained(candidates + [valid_prog]) is False


def test_fixture_15_missing_subset_support():
    """
    Fixture 15: Missing subset support demonstration with real transaction database.
    Proves that knowing only supp(A union B) is insufficient to compute conf(A => B),
    and verifies that compute_rule_metrics correctly computes subset support supp(A)
    and matches independent calculation.
    """
    from src.dsl.metrics import compute_itemset_support, compute_rule_metrics
    
    transactions = [{"a", "b"}, {"a", "b"}, {"a", "c"}, {"b", "c"}]
    ante = {"a"}
    cons = {"b"}
    
    supp_union = compute_itemset_support(ante | cons, transactions)
    assert supp_union == 0.50
    
    supp_ante = compute_itemset_support(ante, transactions)
    assert supp_ante == 0.75
    
    expected_conf = 2.0 / 3.0
    supp, conf, _ = compute_rule_metrics(ante, cons, transactions)
    
    assert supp == 0.50
    assert abs(conf - expected_conf) < 1e-6
    assert conf != supp_union


# ---------------------------------------------------------------------------
# Codex Review Round 2 Probes (R1 & R2)
# ---------------------------------------------------------------------------

def test_r1_context_change_unsatisfiable_to_valid():
    """
    R1 Probe: Program with count(union, root) in [3,3].
    - Validate at L=2 -> UNSATISFIABLE (0 rules).
    - Validate SAME object at L=3 -> dynamically promoted to VALID (6 rules).
    - Validate SAME object back at L=2 -> UNSATISFIABLE (0 rules).
    - Fresh object validated directly at L=3 -> VALID (6 rules, identical to reused object).
    """
    tax = Taxonomy(root_id="root")
    tax.add_node("root")
    tax.add_node("a", is_leaf=True, parent_id="root")
    tax.add_node("b", is_leaf=True, parent_id="root")
    tax.add_node("c", is_leaf=True, parent_id="root")
    tax.finalize_and_validate()

    raw_prog = {
        "program_id": "p_three_items",
        "atoms": [{"scope": "union", "node_id": "root", "lower": 3, "upper": 3}]
    }

    # 1. Validate at L=2
    p = Program.from_dict(raw_prog)
    p.validate_semantic(tax, max_length=2)
    assert p.status == ProgramStatus.UNSATISFIABLE

    # Count valid rules at L=2
    enum_l2 = ExhaustiveEnumerator(items=["a", "b", "c"], transactions=[{"a", "b", "c"}], max_length=2)
    rules_l2, _ = enum_l2.evaluate_union([p], tax)
    assert len(rules_l2) == 0

    # 2. Re-validate SAME object at L=3
    p.validate_semantic(tax, max_length=3)
    assert p.status == ProgramStatus.VALID

    enum_l3 = ExhaustiveEnumerator(items=["a", "b", "c"], transactions=[{"a", "b", "c"}], max_length=3)
    rules_l3, _ = enum_l3.evaluate_union([p], tax)
    # At L=3, rules with 3 items: {a}=>{b,c}, {b}=>{a,c}, {c}=>{a,b}, {a,b}=>{c}, {a,c}=>{b}, {b,c}=>{a} (6 rules)
    assert len(rules_l3) == 6

    # 3. Re-validate SAME object back at L=2
    p.validate_semantic(tax, max_length=2)
    assert p.status == ProgramStatus.UNSATISFIABLE
    rules_l2_again, _ = enum_l2.evaluate_union([p], tax)
    assert len(rules_l2_again) == 0

    # 4. Fresh object directly validated at L=3
    p_fresh = Program.from_dict(raw_prog)
    p_fresh.validate_semantic(tax, max_length=3)
    assert p_fresh.status == ProgramStatus.VALID
    rules_l3_fresh, _ = enum_l3.evaluate_union([p_fresh], tax)
    assert len(rules_l3_fresh) == 6


def test_r2_negated_construct_rejected_as_unsupported():
    """
    R2 Probe: Atom containing 'negated: true' must be rejected as UNSUPPORTED,
    not silently stripped to become valid.
    """
    tax = Taxonomy(root_id="root")
    tax.add_node("root")
    tax.add_node("a", is_leaf=True, parent_id="root")
    tax.add_node("b", is_leaf=True, parent_id="root")
    tax.finalize_and_validate()

    raw_prog = {
        "program_id": "p_negated",
        "atoms": [{
            "scope": "antecedent",
            "node_id": "a",
            "lower": 1,
            "upper": 1,
            "negated": True
        }],
        "evidence": [],
        "status": "candidate"
    }
    prog = Program.from_dict(raw_prog)
    assert prog.status == ProgramStatus.UNSUPPORTED
    assert "negated" in prog.error_message

    # Validate semantic must retain UNSUPPORTED
    prog.validate_semantic(tax, max_length=2)
    assert prog.status == ProgramStatus.UNSUPPORTED

    # evaluate_program must reject the rule {a} => {b}
    is_acc = evaluate_program(prog, {"a"}, {"b"}, tax)
    assert is_acc is False


def test_r2_strict_schema_unknown_fields_and_types():
    """
    R2 Probe: Strict schema enforcement rejects unknown fields, non-string node_id,
    and invalid evidence links.
    """
    # 1. Unknown field in program
    p1 = Program.from_dict({
        "program_id": "p1",
        "unknown_flag": 42,
        "atoms": [{"scope": "antecedent", "node_id": "a", "lower": 1, "upper": 1}]
    })
    assert p1.status == ProgramStatus.PARSE_ERROR
    assert "unknown_flag" in p1.error_message

    # 2. Unknown field in atom
    p2 = Program.from_dict({
        "program_id": "p2",
        "atoms": [{"scope": "antecedent", "node_id": "a", "lower": 1, "upper": 1, "weight": 0.5}]
    })
    assert p2.status == ProgramStatus.PARSE_ERROR
    assert "weight" in p2.error_message

    # 3. Non-string node_id (int, bool, None)
    p3 = Program.from_dict({
        "program_id": "p3",
        "atoms": [{"scope": "antecedent", "node_id": 123, "lower": 1, "upper": 1}]
    })
    assert p3.status == ProgramStatus.PARSE_ERROR
    assert "node_id must be a non-empty string" in p3.error_message

    # 4. Invalid evidence_span_ids (must be list of strings)
    p4 = Program.from_dict({
        "program_id": "p4",
        "atoms": [{"scope": "antecedent", "node_id": "a", "lower": 1, "upper": 1, "evidence_span_ids": [123]}]
    })
    assert p4.status == ProgramStatus.PARSE_ERROR
    assert "evidence_span_ids" in p4.error_message
