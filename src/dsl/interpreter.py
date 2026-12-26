"""
Reference Interpreter for the Minimal Typed Constraint DSL.
Part of Work Order W1 (II.12 RAG Constraint Mining).

Provides exact, deterministic evaluation of constraints against candidate association rules.
Avoids substring matching and improper boolean composition.
"""

from typing import Set, List, Tuple
from src.dsl.ast import Atom, Program, Scope, ProgramStatus
from src.dsl.taxonomy import Taxonomy


def evaluate_atom(atom: Atom, A: Set[str], B: Set[str], taxonomy: Taxonomy) -> bool:
    """
    Evaluates an individual atomic constraint against rule r = (A, B).
    
    A: Antecedent item set
    B: Consequent item set
    taxonomy: Taxonomy tree defining category-to-leaves mapping
    """
    # 1. Determine target items by scope
    if atom.scope == Scope.ANTECEDENT:
        target_items = A
    elif atom.scope == Scope.CONSEQUENT:
        target_items = B
    elif atom.scope == Scope.UNION:
        target_items = A | B
    else:
        raise ValueError(f"Unknown scope: {atom.scope}")

    # 2. Retrieve leaves for the target node (exact match)
    node_leaves = taxonomy.get_leaves(atom.node_id)

    # 3. Exact set intersection count (No substring matching!)
    matched_count = len(target_items & node_leaves)

    # 4. Check cardinality bounds
    return atom.lower <= matched_count <= atom.upper


def evaluate_program(program: Program, A: Set[str], B: Set[str], taxonomy: Taxonomy) -> bool:
    """
    Evaluates a candidate program P against rule r = (A, B).
    Semantics: Conjunction (AND) of all atoms in program.
    If program status is not VALID, returns False.
    """
    if program.status != ProgramStatus.VALID:
        return False

    for atom in program.atoms:
        if not evaluate_atom(atom, A, B, taxonomy):
            return False
    return True


def evaluate_union(
    programs: List[Program], 
    A: Set[str], 
    B: Set[str], 
    taxonomy: Taxonomy
) -> Tuple[bool, int]:
    """
    Evaluates a collection of candidate programs (disjunction/union) against rule r = (A, B).
    
    Returns:
        (is_accepted, bitmask)
        - is_accepted: True if at least one program accepts the rule
        - bitmask: Integer where bit j (1 << j) is 1 iff program j accepts the rule
    """
    bitmask = 0
    for j, prog in enumerate(programs):
        if evaluate_program(prog, A, B, taxonomy):
            bitmask |= (1 << j)
            
    is_accepted = (bitmask > 0)
    return is_accepted, bitmask
