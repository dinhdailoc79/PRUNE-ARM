"""
Taxonomy representation and Laminar property validation for constraint mining.
Part of Work Order W1 (II.12 RAG Constraint Mining).
"""

from typing import Dict, Set, List, Optional, Any
from dataclasses import dataclass, field


class TaxonomyError(Exception):
    """Base exception for taxonomy related errors."""
    pass


class TaxonomyOverlapError(TaxonomyError):
    """Raised when the taxonomy violates the laminar property (multi-label / partial overlap)."""
    pass


class TaxonomyStructureError(TaxonomyError):
    """Raised when the taxonomy has cycles, disconnected roots, or missing nodes."""
    pass


@dataclass
class TaxonomyNode:
    node_id: str
    is_leaf: bool = False
    parent_id: Optional[str] = None
    children: List[str] = field(default_factory=list)
    descendant_leaves: Set[str] = field(default_factory=set)


class Taxonomy:
    """
    Represents a hierarchical category tree over item IDs.
    
    Invariants:
    1. Directed tree rooted at a single root node.
    2. Leaves of the tree correspond 1-to-1 with item IDs.
    3. Laminar condition: For all nodes u, v in the tree,
       leaves(u) and leaves(v) are either disjoint, or one is a subset of the other.
       Multi-label overlap is strictly detected and rejected.
    """

    def __init__(self, root_id: str = "root"):
        self.root_id = root_id
        self.nodes: Dict[str, TaxonomyNode] = {}
        self.leaf_ids: Set[str] = set()

    def add_node(self, node_id: str, is_leaf: bool = False, parent_id: Optional[str] = None) -> None:
        if node_id in self.nodes:
            raise TaxonomyStructureError(f"Duplicate node_id: {node_id}")
        self.nodes[node_id] = TaxonomyNode(node_id=node_id, is_leaf=is_leaf, parent_id=parent_id)
        if is_leaf:
            self.leaf_ids.add(node_id)
        if parent_id is not None:
            if parent_id not in self.nodes:
                raise TaxonomyStructureError(f"Parent {parent_id} does not exist for node {node_id}")
            self.nodes[parent_id].children.append(node_id)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Taxonomy":
        """
        Builds and validates a taxonomy from a dictionary representation.
        Format:
        {
            "root_id": "root",
            "nodes": [
                {"id": "root", "parent": null, "is_leaf": false},
                {"id": "cat_food", "parent": "root", "is_leaf": false},
                {"id": "item_1", "parent": "cat_food", "is_leaf": true},
                ...
            ]
        }
        """
        root_id = data.get("root_id", "root")
        tax = cls(root_id=root_id)
        
        # Order nodes parent-first if possible
        raw_nodes = data.get("nodes", [])
        
        # Check root presence
        root_entries = [n for n in raw_nodes if n["id"] == root_id]
        if not root_entries:
            raise TaxonomyStructureError(f"Root node {root_id} not defined in nodes list")
        
        # Add root first
        tax.add_node(node_id=root_id, is_leaf=root_entries[0].get("is_leaf", False), parent_id=None)
        
        # Add remaining nodes iteratively resolving dependencies
        pending = [n for n in raw_nodes if n["id"] != root_id]
        prev_len = len(pending) + 1
        
        while pending and len(pending) < prev_len:
            prev_len = len(pending)
            still_pending = []
            for n in pending:
                p = n.get("parent")
                if p in tax.nodes:
                    tax.add_node(node_id=n["id"], is_leaf=n.get("is_leaf", False), parent_id=p)
                else:
                    still_pending.append(n)
            pending = still_pending
            
        if pending:
            missing_parents = {n["id"]: n.get("parent") for n in pending}
            raise TaxonomyStructureError(f"Unresolved parents or cycle detected: {missing_parents}")
            
        tax.finalize_and_validate()
        return tax

    def finalize_and_validate(self) -> None:
        """Computes descendant leaves for all nodes and validates laminar property."""
        if self.root_id not in self.nodes:
            raise TaxonomyStructureError(f"Root node '{self.root_id}' is not in nodes")

        # Check leaf uniqueness and compute descendant leaves bottom-up
        visited = set()
        
        def compute_leaves(curr_id: str, path: Set[str]) -> Set[str]:
            if curr_id in path:
                raise TaxonomyStructureError(f"Cycle detected involving node {curr_id}")
            node = self.nodes[curr_id]
            visited.add(curr_id)
            
            if node.is_leaf:
                node.descendant_leaves = {curr_id}
                return node.descendant_leaves
            
            leaves = set()
            for ch in node.children:
                ch_leaves = compute_leaves(ch, path | {curr_id})
                # Check for overlap between siblings (must be disjoint in a tree)
                overlap = leaves & ch_leaves
                if overlap:
                    raise TaxonomyOverlapError(
                        f"Non-disjoint sibling branches under {curr_id}: overlapping items {overlap}"
                    )
                leaves |= ch_leaves
                
            node.descendant_leaves = leaves
            return leaves

        compute_leaves(self.root_id, set())

        # Ensure all nodes were reached from root
        unreached = set(self.nodes.keys()) - visited
        if unreached:
            raise TaxonomyStructureError(f"Nodes disconnected from root: {unreached}")

        # Pairwise Laminar Verification:
        # For every pair (u, v), either leaves(u) and leaves(v) are disjoint,
        # or leaves(u) <= leaves(v), or leaves(v) <= leaves(u).
        node_ids = list(self.nodes.keys())
        for i in range(len(node_ids)):
            u_id = node_ids[i]
            u_leaves = self.nodes[u_id].descendant_leaves
            for j in range(i + 1, len(node_ids)):
                v_id = node_ids[j]
                v_leaves = self.nodes[v_id].descendant_leaves
                
                intersection = u_leaves & v_leaves
                if intersection:
                    is_u_sub_v = u_leaves.issubset(v_leaves)
                    is_v_sub_u = v_leaves.issubset(u_leaves)
                    if not (is_u_sub_v or is_v_sub_u):
                        raise TaxonomyOverlapError(
                            f"Laminar condition violated between '{u_id}' and '{v_id}': "
                            f"partial overlap {intersection} while neither is subset of the other."
                        )

    def get_leaves(self, node_id: str) -> Set[str]:
        """Returns the set of leaf item IDs under node_id."""
        if node_id not in self.nodes:
            raise KeyError(f"Node '{node_id}' does not exist in taxonomy")
        return self.nodes[node_id].descendant_leaves

    def has_node(self, node_id: str) -> bool:
        return node_id in self.nodes

    def is_leaf(self, node_id: str) -> bool:
        return node_id in self.leaf_ids
