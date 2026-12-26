"""
Unit tests for Taxonomy representation and Laminar property validation.
Part of Work Order W1 (II.12 RAG Constraint Mining) — Revision 1.
"""

import pytest
from src.dsl.taxonomy import Taxonomy, TaxonomyOverlapError, TaxonomyStructureError
from tests.fixtures.counterexamples import get_base_taxonomy


def test_valid_taxonomy_leaves():
    tax = get_base_taxonomy()
    assert tax.get_leaves("root") == {
        "item_ham", "item_cheese", "item_wine", "item_champagne", "item_beer", "item_water"
    }
    assert tax.get_leaves("cat_food") == {"item_ham", "item_cheese"}
    assert tax.get_leaves("cat_drinks") == {"item_wine", "item_champagne", "item_beer", "item_water"}
    assert tax.get_leaves("item_ham") == {"item_ham"}
    assert tax.is_leaf("item_ham") is True
    assert tax.is_leaf("cat_food") is False


def test_laminar_disjoint_branches():
    tax = get_base_taxonomy()
    food_leaves = tax.get_leaves("cat_food")
    drinks_leaves = tax.get_leaves("cat_drinks")
    assert food_leaves.isdisjoint(drinks_leaves)


def test_laminar_nesting():
    tax = get_base_taxonomy()
    food_leaves = tax.get_leaves("cat_food")
    root_leaves = tax.get_leaves("root")
    assert food_leaves.issubset(root_leaves)


def test_detect_overlapping_taxonomy_violation_via_production():
    """
    Fixture 8: Non-laminar / multi-label taxonomy must trigger TaxonomyOverlapError
    directly via production tax.finalize_and_validate() API.
    """
    tax = Taxonomy(root_id="root")
    tax.add_node("root", is_leaf=False)
    tax.add_node("cat_breakfast", is_leaf=False, parent_id="root")
    tax.add_node("cat_dairy", is_leaf=False, parent_id="root")
    tax.add_node("item_cereal", is_leaf=True, parent_id="cat_breakfast")
    tax.add_node("item_butter", is_leaf=True, parent_id="cat_dairy")
    tax.add_node("item_shared", is_leaf=True, parent_id="cat_breakfast")
    
    # Introduce multi-label overlap: item_shared is also placed under cat_dairy
    tax.nodes["cat_dairy"].children.append("item_shared")
    
    # Must raise TaxonomyOverlapError directly in production method
    with pytest.raises(TaxonomyOverlapError) as exc_info:
        tax.finalize_and_validate()
        
    assert "Non-disjoint sibling branches" in str(exc_info.value) or "Laminar condition violated" in str(exc_info.value)


def test_detect_cycle():
    """Cycles in taxonomy must be rejected."""
    tax = Taxonomy(root_id="root")
    tax.add_node("root", is_leaf=False)
    tax.add_node("A", is_leaf=False, parent_id="root")
    tax.add_node("B", is_leaf=False, parent_id="A")
    # Manually introduce cycle
    tax.nodes["A"].children.append("root")
    
    with pytest.raises(TaxonomyStructureError):
        tax.finalize_and_validate()


def test_missing_parent():
    """Node with non-existent parent must be rejected."""
    tax = Taxonomy(root_id="root")
    tax.add_node("root", is_leaf=False)
    with pytest.raises(TaxonomyStructureError):
        tax.add_node("item_1", is_leaf=True, parent_id="non_existent_cat")
