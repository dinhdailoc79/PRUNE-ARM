# PRUNE-ARM: Neuro-Symbolic Constraint Compilation for Task-Relevant Association Rule Mining under Natural Language Policies

Official reproducibility repository for **TAIMMA 2027 (Paper #503, Springer CCIS)**:
> **PRUNE-ARM: Neuro-Symbolic Constraint Compilation for Task-Relevant Association Rule Mining under Natural Language Policies**  
> Dai Loc Dinh, Phi Hoc Tran, Gia Phu Ho, Trong Tai Nguyen, and Thu Le  
> *Department of Artificial Intelligence, FPT University, Ho Chi Minh City, Vietnam*

---

## Repository Contents

This repository provides all versioned schemas, authored task/passage fixtures, reference rule catalogs, executable parity tests, and raw timing/fidelity manifests reported in the paper:

- `schemas/` — Versioned JSON contract schema (`output_schema.json`), encoded Stroke vocabulary and discovery quartile cutoffs (`public_schema.json`), and SHA-256 checksums (`SCHEMA_VERSION.json`).
- `fixtures/` — Authored 12-task R1 pilot prompts, reference JSON policies (`tasks_and_references.json`), retrieval passages (`corpus.json`, `retrieval.json`), archived zero-shot responses (`responses/`), stratified seed split definitions (`split_and_encoding.json`), and exact 42-cell canonical reference rule sets (`rules_by_cell/`).
- `data/raw/` — Public benchmark tables evaluated in R2 (`healthcare_dataset_stroke.csv`, 5,110 records; `groceries_transactions.csv`, 9,835 baskets), matching the SHA-256 digests in `manifests/PROTOCOL.json`.
- `src/` — Deterministic constraint validator, policy DSL AST/interpreter, and constrained mining modules.
- `benchmarks/` — Deterministic 42-cell / 7-pipeline offline benchmark (`run_support_closed_comparison_rev2.py`).
- `tests/` — Executable verification suite, including independent exhaustive brute-force enumeration boundary parity checks (`test_exhaustive_boundary_parity.py`) and targeted semantic/denominator probes (`test_targeted_probes.py`).
- `manifests/` — Locked execution protocol (`PROTOCOL.json`), all 882 timed run records (`raw_records.jsonl`), 42-cell support and timing summaries (`support_profile.csv`, `timing_summary.csv`, `parity.csv`, `monotonicity.csv`), Stroke holdout hypergeometric/Holm validation (`validation_summary.csv`), 14-cell native C secondary grid (`secondary_grid_timing.csv`, `secondary_grid_parity.csv`), R1 extraction fidelity logs (`r1_fidelity_summary.csv`, `r1_fidelity_by_response.csv`, `evaluations.json`), and camera-ready component diagnostics (`camera_ready_diagnostics.json`).

---

## Quick Verification (100% Offline, Zero API Calls)

Install dependencies (Python 3.11+):

```bash
pip install -r requirements.txt
```

Run the offline unit, schema-contract, denominator-invariance, and exhaustive brute-force enumeration parity tests:

```bash
pytest -q tests/test_exhaustive_boundary_parity.py tests/test_stroke_rag_contract.py tests/test_metrics.py tests/test_dsl_interpreter.py
```

---

## License

Released under the [MIT License](LICENSE).
