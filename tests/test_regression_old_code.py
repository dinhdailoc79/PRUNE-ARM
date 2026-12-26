"""
Regression unit tests exposing the 3 specific architectural bugs in original scaffold code.
Part of Work Order W1 (II.12 RAG Constraint Mining) — Revision 1.

Bugs documented:
1. Category exclusion AND vs OR bug (allowing excluded items if only in one side).
2. Substring matching bug ('ham' substring matching 'champagne').
3. Coverage reporting 100% when gold rules are empty/missing.
"""

import pytest
import pandas as pd
from src.dsl.taxonomy import Taxonomy
from src.dsl.ast import Program, Atom, Scope, ProgramStatus
from src.dsl.interpreter import evaluate_program
from src.dsl.metrics import compute_formal_recall
from src.evaluation import compute_coverage


def test_regression_bug_1_exclusion_logic():
    """
    Bug 1 in old constraint_generator.py:
    Old code used:
    mask = ~((rules['antecedents'].apply(contains_cat)) & (rules['consequents'].apply(contains_cat)))
    This mistakenly retains rules that contain the forbidden category in the antecedent
    as long as it does not appear in the consequent!
    
    In the new DSL:
    Exclusion is expressed on UNION (or on each side with upper=0).
    Rule r = {forbidden_item} => {clean_item} MUST be rejected!
    """
    tax = Taxonomy(root_id="root")
    tax.add_node("root")
    tax.add_node("cat_forbidden", parent_id="root")
    tax.add_node("cat_clean", parent_id="root")
    tax.add_node("item_bad", is_leaf=True, parent_id="cat_forbidden")
    tax.add_node("item_good", is_leaf=True, parent_id="cat_clean")
    tax.finalize_and_validate()

    # Constraint: Exclude cat_forbidden from rule entirely (scope=union, upper=0)
    prog = Program(
        program_id="p_exclude_forbidden",
        atoms=[
            Atom(scope=Scope.UNION, node_id="cat_forbidden", lower=0, upper=0)
        ],
        status=ProgramStatus.VALID
    )

    # Rule r1: {item_bad} => {item_good}
    # Old buggy logic: contains_cat in A = True, in B = False -> (True & False) = False -> ~False = True (KEPT!)
    # New correct DSL logic: union contains item_bad -> count = 1 > 0 -> FALSE (REJECTED!)
    assert evaluate_program(prog, {"item_bad"}, {"item_good"}, tax) is False
    assert evaluate_program(prog, {"item_good"}, {"item_bad"}, tax) is False
    
    # Only clean items on both sides is accepted
    tax.add_node("item_clean_2", is_leaf=True, parent_id="cat_clean")
    tax.finalize_and_validate()
    assert evaluate_program(prog, {"item_good"}, {"item_clean_2"}, tax) is True


def test_regression_bug_2_substring_matching():
    """
    Bug 2 in old constraint_generator.py:
    Old code used: 'item_name.lower() in str(x).lower()'
    Therefore 'ham' matches 'champagne' because 'ham' is a substring of 'champagne'!
    
    In the new DSL:
    Exact string ID match is strictly enforced.
    """
    tax = Taxonomy(root_id="root")
    tax.add_node("root")
    tax.add_node("item_ham", is_leaf=True, parent_id="root")
    tax.add_node("item_champagne", is_leaf=True, parent_id="root")
    tax.add_node("item_bread", is_leaf=True, parent_id="root")
    tax.finalize_and_validate()

    # Program requiring item_ham in antecedent
    prog = Program(
        program_id="p_require_ham",
        atoms=[Atom(scope=Scope.ANTECEDENT, node_id="item_ham", lower=1, upper=1)],
        status=ProgramStatus.VALID
    )

    # Rule with item_champagne in antecedent MUST NOT match item_ham!
    assert evaluate_program(prog, {"item_champagne"}, {"item_bread"}, tax) is False
    assert evaluate_program(prog, {"item_ham"}, {"item_bread"}, tax) is True


def test_regression_bug_3_empty_gold_coverage_calls_production():
    """
    Bug 3 in old evaluation.py:
    Calls production compute_coverage() directly to prove that it returns 100.0
    when expert_interesting_rules is empty.
    
    Then verifies that the new formal metric compute_formal_recall() returns None (NA).
    """
    empty_df = pd.DataFrame(columns=["antecedents", "consequents"])
    non_empty_df = pd.DataFrame([
        {"antecedents": ["A"], "consequents": ["B"]}
    ])

    # 1. Calling production code from src.evaluation directly:
    old_coverage_empty = compute_coverage(non_empty_df, empty_df)
    assert old_coverage_empty == 100.0, "Proves bug in old evaluation.py: returns 100.0 when gold is empty!"

    # 2. Calling new formal metric:
    assert compute_formal_recall({("A", "B")}, set()) is None, "Formal metric must return None (NA), not 1.0 or 100.0!"
