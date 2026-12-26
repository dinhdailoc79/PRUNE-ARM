"""
Abstract Syntax Tree (AST) and data classes for the Minimal Typed Constraint DSL.
Part of Work Order W1 (II.12 RAG Constraint Mining) — Revision 1.

Strictly enforces:
- Immutable error states (parse_error is never overwritten to valid).
- Strict primitive type checking (no floats, no bools as int).
- Mandatory non-empty atoms.
- Non-empty evidence spans (end > start).
- Clear separation between logical validation (offline) and provenance validation (RAG).
"""

from enum import Enum
from typing import List, Optional, Dict, Any, Set
from dataclasses import dataclass, field


class Scope(str, Enum):
    ANTECEDENT = "antecedent"
    CONSEQUENT = "consequent"
    UNION = "union"


class ProgramStatus(str, Enum):
    CANDIDATE = "candidate"
    VALID = "valid"
    UNSATISFIABLE = "unsatisfiable"
    UNSUPPORTED = "unsupported"
    PARSE_ERROR = "parse_error"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    ABSTAIN = "abstain"


def _is_strict_int(val: Any) -> bool:
    """Returns True iff val is strictly an int and not a bool or float."""
    return type(val) is int and not isinstance(val, bool)


@dataclass
class EvidenceSpan:
    doc_id: str
    version: str
    start: int
    end: int
    span_id: Optional[str] = None
    text_snippet: Optional[str] = None

    def validate(self) -> None:
        if not self.doc_id or not isinstance(self.doc_id, str):
            raise ValueError("Evidence doc_id must be a non-empty string")
        if not self.version or not isinstance(self.version, str):
            raise ValueError("Evidence version must be a non-empty string")
        if not _is_strict_int(self.start) or self.start < 0:
            raise ValueError(f"Evidence start offset must be a non-negative int: {self.start} (type={type(self.start)})")
        if not _is_strict_int(self.end):
            raise ValueError(f"Evidence end offset must be an int: {self.end} (type={type(self.end)})")
        if self.end <= self.start:
            raise ValueError(f"Evidence span must be non-empty (end > start), got start={self.start}, end={self.end}")

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "doc_id": self.doc_id,
            "version": self.version,
            "start": self.start,
            "end": self.end
        }
        if self.span_id is not None:
            d["span_id"] = self.span_id
        if self.text_snippet is not None:
            d["text_snippet"] = self.text_snippet
        return d


@dataclass
class Atom:
    scope: Scope
    node_id: str
    lower: int
    upper: int
    atom_id: Optional[str] = None
    evidence_span_ids: List[str] = field(default_factory=list)

    def validate(self) -> None:
        if not isinstance(self.scope, Scope):
            raise ValueError(f"Invalid scope: {self.scope}")
        if not self.node_id or not isinstance(self.node_id, str):
            raise ValueError("node_id must be a non-empty string")
        if not _is_strict_int(self.lower) or self.lower < 0:
            raise ValueError(f"lower bound must be a non-negative int: {self.lower} (type={type(self.lower)})")
        if not _is_strict_int(self.upper) or self.upper < 0:
            raise ValueError(f"upper bound must be a non-negative int: {self.upper} (type={type(self.upper)})")
        if self.lower > self.upper:
            raise ValueError(f"Contradiction: lower ({self.lower}) > upper ({self.upper})")

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "scope": self.scope.value,
            "node_id": self.node_id,
            "lower": self.lower,
            "upper": self.upper,
        }
        if self.atom_id is not None:
            d["atom_id"] = self.atom_id
        if self.evidence_span_ids:
            d["evidence_span_ids"] = list(self.evidence_span_ids)
        return d


ALLOWED_PROGRAM_KEYS = {"program_id", "atoms", "evidence", "status", "notes"}
ALLOWED_ATOM_KEYS = {"scope", "node_id", "lower", "upper", "atom_id", "evidence_span_ids"}
ALLOWED_EVIDENCE_KEYS = {"doc_id", "version", "start", "end", "span_id", "text_snippet"}


@dataclass
class Program:
    program_id: str
    atoms: List[Atom] = field(default_factory=list)
    evidence: List[EvidenceSpan] = field(default_factory=list)
    status: ProgramStatus = ProgramStatus.CANDIDATE
    error_message: Optional[str] = None
    last_validated_context: Optional[Dict[str, Any]] = None

    def validate_syntactic(self) -> None:
        if not self.program_id or not isinstance(self.program_id, str):
            raise ValueError("program_id must be a non-empty string")
        if not self.atoms or len(self.atoms) == 0:
            raise ValueError("Program must contain at least one atomic constraint (atoms cannot be empty)")
        for ev in self.evidence:
            ev.validate()
        for atom in self.atoms:
            atom.validate()

    def validate_semantic(
        self, 
        taxonomy: Any, 
        max_length: int = 5,
        require_provenance: bool = False
    ) -> "Program":
        """
        Validates the program against the taxonomy and length bound L in a specific context.
        
        Guarantees:
        - Intrinsic syntax/parse errors (PARSE_ERROR, UNSUPPORTED) are immutable.
        - Semantic feasibility (UNSATISFIABLE vs VALID) is dynamically re-evaluated
          for the given context (taxonomy, max_length, require_provenance) to prevent
          stale context caching across different length bounds (R1 fix).
        - Empty atom list is always rejected as PARSE_ERROR.
        - require_provenance=True validates evidence mapping for RAG pipelines.
        - require_provenance=False performs pure logical validation for offline benchmarks.
        """
        # Intrinsic parse and unsupported errors cannot be repaired by context changes
        if self.status in (ProgramStatus.PARSE_ERROR, ProgramStatus.UNSUPPORTED):
            return self

        try:
            self.validate_syntactic()
        except ValueError as e:
            # Check if failure is due to lower > upper contradiction
            if "lower" in str(e) and "> upper" in str(e):
                self.status = ProgramStatus.UNSATISFIABLE
            else:
                self.status = ProgramStatus.PARSE_ERROR
            self.error_message = str(e)
            return self

        # 1. Provenance validation (if enabled)
        if require_provenance:
            if not self.evidence or len(self.evidence) == 0:
                self.status = ProgramStatus.INSUFFICIENT_EVIDENCE
                self.error_message = "require_provenance is True but program evidence list is empty"
                return self
                
            valid_span_ids = {ev.span_id for ev in self.evidence if ev.span_id is not None}
            for atom in self.atoms:
                if not atom.evidence_span_ids or len(atom.evidence_span_ids) == 0:
                    self.status = ProgramStatus.INSUFFICIENT_EVIDENCE
                    self.error_message = f"Atom for node '{atom.node_id}' has no linked evidence span IDs"
                    return self
                for sid in atom.evidence_span_ids:
                    if sid not in valid_span_ids:
                        self.status = ProgramStatus.INSUFFICIENT_EVIDENCE
                        self.error_message = f"Atom references non-existent evidence span_id: {sid}"
                        return self

        # 2. Taxonomy membership check
        for atom in self.atoms:
            if not taxonomy.has_node(atom.node_id):
                self.status = ProgramStatus.PARSE_ERROR
                self.error_message = f"Target node '{atom.node_id}' does not exist in taxonomy dictionary"
                return self

        # 3. Semantic Unsatisfiability checks for the given context
        # a) Lower bound exceeding max rule length L
        for atom in self.atoms:
            if atom.lower > max_length:
                self.status = ProgramStatus.UNSATISFIABLE
                self.error_message = f"Atom lower bound ({atom.lower}) exceeds max rule length L ({max_length})"
                return self

        # b) Disjoint categories with lower bounds summing > L
        for scope in [Scope.ANTECEDENT, Scope.CONSEQUENT, Scope.UNION]:
            scope_atoms = [a for a in self.atoms if a.scope == scope and a.lower > 0]
            for i in range(len(scope_atoms)):
                a1 = scope_atoms[i]
                leaves1 = taxonomy.get_leaves(a1.node_id)
                for j in range(i + 1, len(scope_atoms)):
                    a2 = scope_atoms[j]
                    leaves2 = taxonomy.get_leaves(a2.node_id)
                    if leaves1.isdisjoint(leaves2):
                        if a1.lower + a2.lower > max_length:
                            self.status = ProgramStatus.UNSATISFIABLE
                            self.error_message = (
                                f"Joint infeasibility in scope '{scope.value}': disjoint nodes "
                                f"'{a1.node_id}' (lower={a1.lower}) and '{a2.node_id}' (lower={a2.lower}) "
                                f"sum to {a1.lower + a2.lower} > L ({max_length})"
                            )
                            return self

        # c) Single leaf item demanded in both antecedent and consequent (A and B must be disjoint)
        ante_single_items = {
            a.node_id for a in self.atoms 
            if a.scope == Scope.ANTECEDENT and a.lower >= 1 and taxonomy.is_leaf(a.node_id)
        }
        cons_single_items = {
            a.node_id for a in self.atoms 
            if a.scope == Scope.CONSEQUENT and a.lower >= 1 and taxonomy.is_leaf(a.node_id)
        }
        shared_demands = ante_single_items & cons_single_items
        if shared_demands:
            self.status = ProgramStatus.UNSATISFIABLE
            self.error_message = f"Disjointness contradiction: item(s) {shared_demands} required in both antecedent and consequent"
            return self

        # Context validation succeeded
        self.status = ProgramStatus.VALID
        self.error_message = None
        self.last_validated_context = {
            "taxonomy_nodes": len(taxonomy.nodes) if hasattr(taxonomy, "nodes") else id(taxonomy),
            "max_length": max_length,
            "require_provenance": require_provenance
        }
        return self

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Program":
        """
        Parses a dictionary into a Program instance with strict schema enforcement (R2 fix).
        Rejects unknown properties and unsupported constructs like 'negated'.
        """
        if not isinstance(data, dict):
            prog = cls(program_id="invalid", status=ProgramStatus.PARSE_ERROR)
            prog.error_message = "Input data must be a dictionary"
            return prog

        # Strict top-level field validation (additionalProperties: false)
        extra_prog_keys = set(data.keys()) - ALLOWED_PROGRAM_KEYS
        if extra_prog_keys:
            if "negated" in extra_prog_keys:
                return cls(
                    program_id=str(data.get("program_id", "invalid")), 
                    status=ProgramStatus.UNSUPPORTED,
                    error_message="Unsupported field 'negated' in program"
                )
            return cls(
                program_id=str(data.get("program_id", "invalid")), 
                status=ProgramStatus.PARSE_ERROR,
                error_message=f"Unknown fields in program: {sorted(extra_prog_keys)}"
            )

        p_id = data.get("program_id")
        if not p_id or not isinstance(p_id, str):
            prog = cls(program_id="invalid", status=ProgramStatus.PARSE_ERROR)
            prog.error_message = "program_id must be a non-empty string"
            return prog

        raw_atoms = data.get("atoms")
        if raw_atoms is None or not isinstance(raw_atoms, list) or len(raw_atoms) == 0:
            prog = cls(program_id=p_id, status=ProgramStatus.PARSE_ERROR)
            prog.error_message = "atoms must be a non-empty list of atom dictionaries"
            return prog

        raw_ev = data.get("evidence", [])
        if not isinstance(raw_ev, list):
            prog = cls(program_id=p_id, status=ProgramStatus.PARSE_ERROR)
            prog.error_message = "evidence must be a list"
            return prog

        evidence = []
        for e in raw_ev:
            if not isinstance(e, dict):
                prog = cls(program_id=p_id, status=ProgramStatus.PARSE_ERROR)
                prog.error_message = "evidence entries must be dictionaries"
                return prog
            
            # Strict evidence field check
            extra_ev_keys = set(e.keys()) - ALLOWED_EVIDENCE_KEYS
            if extra_ev_keys:
                prog = cls(program_id=p_id, status=ProgramStatus.PARSE_ERROR)
                prog.error_message = f"Unknown fields in evidence: {sorted(extra_ev_keys)}"
                return prog

            try:
                ev = EvidenceSpan(
                    doc_id=e["doc_id"],
                    version=e["version"],
                    start=e["start"],
                    end=e["end"],
                    span_id=e.get("span_id"),
                    text_snippet=e.get("text_snippet")
                )
                ev.validate()
                evidence.append(ev)
            except Exception as ex:
                prog = cls(program_id=p_id, status=ProgramStatus.PARSE_ERROR)
                prog.error_message = f"Evidence parsing error: {ex}"
                return prog

        atoms = []
        for a in raw_atoms:
            if not isinstance(a, dict):
                prog = cls(program_id=p_id, status=ProgramStatus.PARSE_ERROR)
                prog.error_message = "atom entries must be dictionaries"
                return prog

            # Strict atom field check (additionalProperties: false)
            extra_atom_keys = set(a.keys()) - ALLOWED_ATOM_KEYS
            if extra_atom_keys:
                if "negated" in extra_atom_keys:
                    prog = cls(program_id=p_id, status=ProgramStatus.UNSUPPORTED)
                    prog.error_message = f"Unsupported construct 'negated' in atom for node '{a.get('node_id')}'"
                    return prog
                prog = cls(program_id=p_id, status=ProgramStatus.PARSE_ERROR)
                prog.error_message = f"Unknown fields in atom: {sorted(extra_atom_keys)}"
                return prog
            
            # Scope validation
            scope_val = a.get("scope")
            try:
                scope = Scope(scope_val)
            except ValueError:
                prog = cls(program_id=p_id, status=ProgramStatus.PARSE_ERROR)
                prog.error_message = f"Invalid scope '{scope_val}'. Must be one of {[s.value for s in Scope]}"
                return prog

            # Node ID strict validation (must be non-empty string, no silent str() cast)
            node_id = a.get("node_id")
            if not isinstance(node_id, str) or len(node_id.strip()) == 0:
                prog = cls(program_id=p_id, status=ProgramStatus.PARSE_ERROR)
                prog.error_message = f"node_id must be a non-empty string, got {node_id} (type={type(node_id).__name__})"
                return prog

            lower = a.get("lower")
            upper = a.get("upper")

            # Primitive strict type checks
            if not _is_strict_int(lower) or lower < 0:
                prog = cls(program_id=p_id, status=ProgramStatus.PARSE_ERROR)
                prog.error_message = f"lower bound must be a non-negative int, got {lower} (type={type(lower)})"
                return prog
            if not _is_strict_int(upper) or upper < 0:
                prog = cls(program_id=p_id, status=ProgramStatus.PARSE_ERROR)
                prog.error_message = f"upper bound must be a non-negative int, got {upper} (type={type(upper)})"
                return prog
            # Evidence span IDs validation
            raw_sids = a.get("evidence_span_ids")
            if raw_sids is not None:
                if not isinstance(raw_sids, list) or not all(isinstance(sid, str) and len(sid) > 0 for sid in raw_sids):
                    prog = cls(program_id=p_id, status=ProgramStatus.PARSE_ERROR)
                    prog.error_message = f"evidence_span_ids must be a list of non-empty strings, got {raw_sids}"
                    return prog
            evidence_span_ids = raw_sids if raw_sids else []

            atom = Atom(
                scope=scope,
                node_id=node_id,
                lower=lower,
                upper=upper,
                atom_id=a.get("atom_id"),
                evidence_span_ids=evidence_span_ids
            )
            atoms.append(atom)

            if lower > upper:
                prog = cls(program_id=p_id, atoms=atoms, evidence=evidence, status=ProgramStatus.UNSATISFIABLE)
                prog.error_message = f"Contradiction: lower ({lower}) > upper ({upper})"
                return prog

        # Successfully parsed into candidate AST
        return cls(program_id=p_id, atoms=atoms, evidence=evidence, status=ProgramStatus.CANDIDATE)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "program_id": self.program_id,
            "atoms": [a.to_dict() for a in self.atoms],
            "evidence": [e.to_dict() for e in self.evidence],
            "status": self.status.value
        }
