"""
Comprehensive Counterexample Fixtures required by Section 6 of 01_METHOD_SPEC.md.
Part of Work Order W1 (II.12 RAG Constraint Mining).
"""

from typing import Dict, Any, List, Set
from src.dsl.taxonomy import Taxonomy
from src.dsl.ast import Program, Atom, Scope, EvidenceSpan, ProgramStatus


def get_base_taxonomy() -> Taxonomy:
    """
    Standard test taxonomy with 6 items:
    root
      ├── cat_food
      │     ├── item_ham
      │     └── item_cheese
      └── cat_drinks
            ├── item_wine
            ├── item_champagne
            ├── item_beer
            └── item_water
    """
    tax_data = {
        "root_id": "root",
        "nodes": [
            {"id": "root", "parent": None, "is_leaf": False},
            {"id": "cat_food", "parent": "root", "is_leaf": False},
            {"id": "cat_drinks", "parent": "root", "is_leaf": False},
            {"id": "item_ham", "parent": "cat_food", "is_leaf": True},
            {"id": "item_cheese", "parent": "cat_food", "is_leaf": True},
            {"id": "item_wine", "parent": "cat_drinks", "is_leaf": True},
            {"id": "item_champagne", "parent": "cat_drinks", "is_leaf": True},
            {"id": "item_beer", "parent": "cat_drinks", "is_leaf": True},
            {"id": "item_water", "parent": "cat_drinks", "is_leaf": True},
        ]
    }
    return Taxonomy.from_dict(tax_data)


def get_sample_transactions() -> List[Set[str]]:
    return [
        {"item_ham", "item_cheese", "item_wine"},
        {"item_ham", "item_cheese", "item_champagne"},
        {"item_ham", "item_beer", "item_water"},
        {"item_cheese", "item_champagne", "item_water"},
        {"item_ham", "item_cheese", "item_wine", "item_champagne"},
    ]


# Fixture 1: Substring vs Exact ID ('ham' vs 'champagne')
# A rule containing ONLY champagne should NOT match a constraint demanding 'ham'
FIX_1_EVIDENCE = [EvidenceSpan(doc_id="doc1", version="v1", start=0, end=10, span_id="s1")]
FIX_1_PROGRAM = Program(
    program_id="p_ham_exact",
    atoms=[Atom(scope=Scope.ANTECEDENT, node_id="item_ham", lower=1, upper=1, evidence_span_ids=["s1"])],
    evidence=FIX_1_EVIDENCE,
    status=ProgramStatus.VALID
)

# Fixture 2: Negation on one side (upper=0 on antecedent, but item allowed in consequent)
FIX_2_PROGRAM = Program(
    program_id="p_negation_one_side",
    atoms=[
        Atom(scope=Scope.ANTECEDENT, node_id="item_wine", lower=0, upper=0, evidence_span_ids=["s1"]),
        Atom(scope=Scope.CONSEQUENT, node_id="item_wine", lower=1, upper=1, evidence_span_ids=["s1"]),
    ],
    evidence=FIX_1_EVIDENCE,
    status=ProgramStatus.VALID
)

# Fixture 3: Requires-all vs Requires-any
# Requires-any: count(cat_drinks) >= 1
FIX_3_REQUIRES_ANY = Program(
    program_id="p_requires_any",
    atoms=[Atom(scope=Scope.ANTECEDENT, node_id="cat_drinks", lower=1, upper=4, evidence_span_ids=["s1"])],
    evidence=FIX_1_EVIDENCE,
    status=ProgramStatus.VALID
)
# Requires-all of {wine, beer}: 2 separate atoms each lower=1
FIX_3_REQUIRES_ALL = Program(
    program_id="p_requires_all",
    atoms=[
        Atom(scope=Scope.ANTECEDENT, node_id="item_wine", lower=1, upper=1, evidence_span_ids=["s1"]),
        Atom(scope=Scope.ANTECEDENT, node_id="item_beer", lower=1, upper=1, evidence_span_ids=["s1"]),
    ],
    evidence=FIX_1_EVIDENCE,
    status=ProgramStatus.VALID
)

# Fixture 4: Nested parent/child category constraints
# E.g. root has lower=2, but cat_food has lower=1
FIX_4_NESTED = Program(
    program_id="p_nested",
    atoms=[
        Atom(scope=Scope.UNION, node_id="root", lower=2, upper=4, evidence_span_ids=["s1"]),
        Atom(scope=Scope.UNION, node_id="cat_food", lower=1, upper=2, evidence_span_ids=["s1"]),
    ],
    evidence=FIX_1_EVIDENCE,
    status=ProgramStatus.VALID
)

# Fixture 5: Disjoint categories whose lower bounds exceed L (L=3, lower_food=2, lower_drinks=2 -> 4 > 3)
FIX_5_DISJOINT_EXCEEDING_L = Program(
    program_id="p_exceeding_L",
    atoms=[
        Atom(scope=Scope.UNION, node_id="cat_food", lower=2, upper=3, evidence_span_ids=["s1"]),
        Atom(scope=Scope.UNION, node_id="cat_drinks", lower=2, upper=3, evidence_span_ids=["s1"]),
    ],
    evidence=FIX_1_EVIDENCE,
    status=ProgramStatus.CANDIDATE
)

# Fixture 6: Both sides demanding the same single item (Impossible since A and B are disjoint)
FIX_6_SAME_ITEM_BOTH_SIDES = Program(
    program_id="p_same_item_both_sides",
    atoms=[
        Atom(scope=Scope.ANTECEDENT, node_id="item_cheese", lower=1, upper=1, evidence_span_ids=["s1"]),
        Atom(scope=Scope.CONSEQUENT, node_id="item_cheese", lower=1, upper=1, evidence_span_ids=["s1"]),
    ],
    evidence=FIX_1_EVIDENCE,
    status=ProgramStatus.CANDIDATE
)

# Fixture 7: Lower > upper contradiction
FIX_7_CONTRADICTION = Program(
    program_id="p_lower_gt_upper",
    atoms=[Atom(scope=Scope.UNION, node_id="item_ham", lower=3, upper=1, evidence_span_ids=["s1"])],
    evidence=FIX_1_EVIDENCE,
    status=ProgramStatus.CANDIDATE
)

# Fixture 8: Multi-label overlapping taxonomy definition (violation of Laminar condition)
FIX_8_OVERLAPPING_TAXONOMY_DATA = {
    "root_id": "root",
    "nodes": [
        {"id": "root", "parent": None, "is_leaf": False},
        {"id": "cat_breakfast", "parent": "root", "is_leaf": False},
        {"id": "cat_dairy", "parent": "root", "is_leaf": False},
        # item_milk is child of both breakfast and dairy -> DAG / multi-label, NOT laminar!
        {"id": "item_milk", "parent": "cat_breakfast", "is_leaf": True},
        {"id": "item_cereal", "parent": "cat_breakfast", "is_leaf": True},
        {"id": "item_butter", "parent": "cat_dairy", "is_leaf": True},
    ]
}

# Fixture 9: Unknown node ID in atom
FIX_9_UNKNOWN_ID = Program(
    program_id="p_unknown_id",
    atoms=[Atom(scope=Scope.UNION, node_id="non_existent_item_999", lower=1, upper=1, evidence_span_ids=["s1"])],
    evidence=FIX_1_EVIDENCE,
    status=ProgramStatus.CANDIDATE
)

# Fixture 10: Two conflicting programs whose union still has results
# P_A requires item_ham in antecedent
# P_B requires item_wine in antecedent (and forbids item_ham)
FIX_10_PROG_A = Program(
    program_id="p_conflicting_A",
    atoms=[Atom(scope=Scope.ANTECEDENT, node_id="item_ham", lower=1, upper=2, evidence_span_ids=["s1"])],
    evidence=FIX_1_EVIDENCE,
    status=ProgramStatus.VALID
)
FIX_10_PROG_B = Program(
    program_id="p_conflicting_B",
    atoms=[
        Atom(scope=Scope.ANTECEDENT, node_id="item_wine", lower=1, upper=2, evidence_span_ids=["s1"]),
        Atom(scope=Scope.ANTECEDENT, node_id="item_ham", lower=0, upper=0, evidence_span_ids=["s1"]),
    ],
    evidence=FIX_1_EVIDENCE,
    status=ProgramStatus.VALID
)

# Fixture 11: Mask mixing between programs
# Program 1 demands ham in A, champagne in B
# Program 2 demands cheese in A, beer in B
# Rule with {ham} => {beer} satisfies half of P1 and half of P2, but satisfies NEITHER program!
FIX_11_PROG_1 = Program(
    program_id="p_mix_1",
    atoms=[
        Atom(scope=Scope.ANTECEDENT, node_id="item_ham", lower=1, upper=1, evidence_span_ids=["s1"]),
        Atom(scope=Scope.CONSEQUENT, node_id="item_champagne", lower=1, upper=1, evidence_span_ids=["s1"]),
    ],
    evidence=FIX_1_EVIDENCE,
    status=ProgramStatus.VALID
)
FIX_11_PROG_2 = Program(
    program_id="p_mix_2",
    atoms=[
        Atom(scope=Scope.ANTECEDENT, node_id="item_cheese", lower=1, upper=1, evidence_span_ids=["s1"]),
        Atom(scope=Scope.CONSEQUENT, node_id="item_beer", lower=1, upper=1, evidence_span_ids=["s1"]),
    ],
    evidence=FIX_1_EVIDENCE,
    status=ProgramStatus.VALID
)

# Fixture 12: Missing evidence span
FIX_12_MISSING_EVIDENCE = Program(
    program_id="p_missing_evidence",
    atoms=[Atom(scope=Scope.UNION, node_id="item_ham", lower=1, upper=1, evidence_span_ids=["non_existent_span"])],
    evidence=[],
    status=ProgramStatus.CANDIDATE
)
