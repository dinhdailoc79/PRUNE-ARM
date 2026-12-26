"""PRUNE-ARM Offline Benchmark R2 Revision 2: Sensitivity across min-support and closed baselines.

Implements WORK_ORDER_R2_REVISION_2_GEMINI.md:
1. Full 42 cells (35 Stroke + 7 Groceries) across 7 support thresholds:
   sigma in [0.001, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.05] with integer cutoffs ceil(sigma * N).
2. 7 Methods all targeting output G:
   - POST_VERTICAL (Bitset unconstrained + filter)
   - PUSH (PRUNE-ARM target pushdown + preparation inside timer)
   - TARGET_FILTER (Target-directed full vocabulary + filter)
   - POST_FP (mlxtend FP-Growth + filter)
   - PROJECTED_FP (Projected permitted vocabulary + FP-Growth + residual filter)
   - SPMF_FPCLOSE_FULL (SPMF FPClose full vocabulary + bounded rule reconstruction + filter)
   - SPMF_FPCLOSE_PROJECTED (SPMF FPClose projected vocabulary + bounded rule reconstruction + residual filter)
3. Method-specific preparation INCLUDED inside timer.
4. Per-repeat parity assertion across all active methods.
5. Monotonicity check G_high_support subset of G_low_support.
6. Common-target validation hypothesis family locked at sigma=0.001 on Stroke.
7. 100% offline, zero API calls, monotonic timing, exact parity assertion.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

import mlxtend
import numpy as np
import pandas as pd
import scipy
from mlxtend.frequent_patterns import fpgrowth
from mlxtend.preprocessing import TransactionEncoder
from scipy.stats import hypergeom
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

STROKE_NUMERIC = ("age", "avg_glucose_level", "bmi")
STROKE_CLINICAL = frozenset((*STROKE_NUMERIC, "hypertension", "heart_disease", "smoking_status"))
STROKE_TARGET = "stroke=1"

GROCERIES_TARGET = "item=whole milk"
GROCERIES_PERMITTED = frozenset([
    "item=yogurt", "item=curd", "item=butter", "item=citrus fruit",
    "item=tropical fruit", "item=pip fruit", "item=root vegetables",
    "item=rolls/buns", "item=white bread", "item=brown bread",
    "item=bottled water", "item=coffee", "item=soda", "item=bottled beer"
])
GROCERIES_REQ_ANY = frozenset(["item=yogurt", "item=curd"])

SUPPORT_LEVELS = ["0.001", "0.0025", "0.005", "0.01", "0.02", "0.04", "0.05"]
STROKE_SEEDS = [42, 123, 2026, 7, 17]

METHODS = [
    "POST_VERTICAL",
    "PUSH",
    "TARGET_FILTER",
    "POST_FP",
    "PROJECTED_FP",
    "SPMF_FPCLOSE_FULL",
    "SPMF_FPCLOSE_PROJECTED"
]

RuleTuple = Tuple[Tuple[str, ...], str, int, int, int, int]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def stroke_allowed(item: str) -> bool:
    field, value = item.split("=", 1)
    return field in STROKE_CLINICAL and value not in {"missing", "Unknown"}


def stroke_relevant(lhs: Tuple[str, ...], rhs: str) -> bool:
    return rhs == STROKE_TARGET and all(stroke_allowed(i) for i in lhs)


def groceries_policy(lhs: Tuple[str, ...], rhs: str) -> bool:
    if rhs != GROCERIES_TARGET:
        return False
    s = set(lhs)
    return s.issubset(GROCERIES_PERMITTED) and bool(s & GROCERIES_REQ_ANY) and 1 <= len(s) <= 3


def encode_stroke(train: pd.DataFrame, validation: pd.DataFrame):
    cuts = {}
    for col in STROKE_NUMERIC:
        values = pd.to_numeric(train[col], errors="coerce").dropna().to_numpy()
        cuts[col] = sorted(set(float(v) for v in np.quantile(values, [0.25, 0.5, 0.75])))
    columns = [c for c in train.columns if c != "id"]

    def transform(frame: pd.DataFrame) -> List[FrozenSet[str]]:
        result = []
        for row in frame.to_dict("records"):
            items = []
            for col in columns:
                val = row[col]
                if col in STROKE_NUMERIC:
                    val_str = "missing" if pd.isna(val) else f"Q{int(np.searchsorted(cuts[col], float(val), side='left')) + 1}"
                elif pd.isna(val):
                    val_str = "missing"
                elif col in {"hypertension", "heart_disease", "stroke"}:
                    val_str = str(int(val))
                else:
                    val_str = str(val)
                items.append(f"{col}={val_str}")
            result.append(frozenset(items))
        return result

    return transform(train), transform(validation), cuts


def load_groceries(path: Path) -> List[FrozenSet[str]]:
    transactions = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip("\r\n")
            if not line_str:
                continue
            parts = line_str.split(",")
            basket = {f"item={raw.strip()}" for raw in parts if raw.strip()}
            transactions.append(frozenset(basket))
    return transactions


def build_masks(transactions: List[FrozenSet[str]], selected: Optional[Set[str]] = None) -> Dict[str, int]:
    masks: Dict[str, int] = {}
    for index, tx in enumerate(transactions):
        bit = 1 << index
        for item in tx:
            if selected is None or item in selected:
                masks[item] = masks.get(item, 0) | bit
    return masks


def gen_rules_from_counts(
    counts: Dict[Tuple[str, ...], int],
    n: int,
    confidence: float,
    lift: float,
    target: Optional[str] = None
) -> List[RuleTuple]:
    rules: List[RuleTuple] = []
    for union, ab in counts.items():
        if len(union) < 2:
            continue
        consequents = [target] if target and target in union else ([] if target else union)
        for rhs in consequents:
            lhs = tuple(sorted(i for i in union if i != rhs))
            a = counts.get(lhs, 0)
            b = counts.get((rhs,), 0)
            if a > 0 and b > 0:
                conf = ab / a
                rule_lift = (ab * n) / (a * b)
                if conf >= confidence and rule_lift >= lift:
                    rules.append((lhs, rhs, n, a, b, ab))
    return rules


def mine_vertical_bitset(
    transactions: List[FrozenSet[str]],
    cutoff: int,
    max_length: int,
    confidence: float,
    lift: float
) -> Tuple[List[RuleTuple], int]:
    n = len(transactions)
    masks = build_masks(transactions)
    items = sorted(i for i, m in masks.items() if m.bit_count() >= cutoff)
    counts: Dict[Tuple[str, ...], int] = {}

    def visit(prefix: Tuple[str, ...], mask: int, start: int):
        for pos in range(start, len(items)):
            item = items[pos]
            child_mask = mask & masks[item]
            cnt = child_mask.bit_count()
            if cnt < cutoff:
                continue
            child = (*prefix, item)
            counts[child] = cnt
            if len(child) < max_length:
                visit(child, child_mask, pos + 1)

    visit((), (1 << n) - 1, 0)
    rules = gen_rules_from_counts(counts, n, confidence, lift, target=None)
    return rules, len(rules)


def mine_target_bitset(
    transactions: List[FrozenSet[str]],
    target: str,
    allowed_items: Optional[Set[str]],
    cutoff: int,
    max_length: int,
    confidence: float,
    lift: float
) -> Tuple[List[RuleTuple], int]:
    n = len(transactions)
    selected = None
    if allowed_items is not None:
        selected = set(allowed_items) | {target}
    masks = build_masks(transactions, selected)
    target_mask = masks.get(target, 0)
    b = target_mask.bit_count()
    if b < cutoff:
        return [], 0

    items = sorted(i for i in masks if i != target)
    rules: List[RuleTuple] = []

    def visit(prefix: Tuple[str, ...], antecedent_mask: int, start: int):
        for pos in range(start, len(items)):
            item = items[pos]
            child_mask = antecedent_mask & masks[item]
            ab = (child_mask & target_mask).bit_count()
            if ab < cutoff:
                continue
            child = (*prefix, item)
            a = child_mask.bit_count()
            conf = ab / a
            rule_lift = (ab * n) / (a * b)
            if conf >= confidence and rule_lift >= lift:
                rules.append((tuple(sorted(child)), target, n, a, b, ab))
            if len(child) < max_length - 1:
                visit(child, child_mask, pos + 1)

    visit((), (1 << n) - 1, 0)
    return rules, len(rules)


def mine_fpgrowth_unconstrained(
    transactions: List[FrozenSet[str]],
    cutoff: int,
    max_length: int,
    confidence: float,
    lift: float
) -> Tuple[List[RuleTuple], int]:
    n = len(transactions)
    enc = TransactionEncoder()
    arr = enc.fit_transform(transactions)
    df = pd.DataFrame(arr, columns=enc.columns_)
    min_sup = (cutoff - 1e-12) / n
    frequent = fpgrowth(df, min_support=min_sup, max_len=max_length, use_colnames=True)
    counts = {tuple(sorted(row.itemsets)): round(float(row.support) * n) for row in frequent.itertuples()}
    rules = gen_rules_from_counts(counts, n, confidence, lift, target=None)
    return rules, len(rules)


def mine_fpgrowth_projected(
    transactions: List[FrozenSet[str]],
    target: str,
    allowed_items: Set[str],
    cutoff: int,
    max_length: int,
    confidence: float,
    lift: float
) -> Tuple[List[RuleTuple], int]:
    n = len(transactions)
    permitted_with_target = allowed_items | {target}
    projected = [frozenset(i for i in t if i in permitted_with_target) for t in transactions]
    enc = TransactionEncoder()
    arr = enc.fit_transform(projected)
    df = pd.DataFrame(arr, columns=enc.columns_)
    min_sup = (cutoff - 1e-12) / n
    frequent = fpgrowth(df, min_support=min_sup, max_len=max_length, use_colnames=True)
    counts = {tuple(sorted(row.itemsets)): round(float(row.support) * n) for row in frequent.itertuples()}
    rules = gen_rules_from_counts(counts, n, confidence, lift, target=target)
    return rules, len(rules)


def run_spmf_fpclose(
    spmf_exe: Path,
    transactions: List[FrozenSet[str]],
    cutoff: int,
    n_full: int,
    target: str,
    vocabulary: Set[str],
    permitted_items: Set[str],
    policy_filter: Any,
    tmp_dir: Path,
    is_projected: bool
) -> Tuple[List[RuleTuple], float]:
    """Runs SPMF FPClose, parses closed itemsets, reconstructs bounded rules, and extracts native time."""
    # Preparation: project if needed, filter empty if needed
    if is_projected:
        tx_list = [frozenset(i for i in t if i in vocabulary) for t in transactions]
    else:
        tx_list = transactions

    nonempty_tx = [t for t in tx_list if t]
    n_nonempty = len(nonempty_tx)

    if n_nonempty == 0 or cutoff > n_full:
        return [], 0.0

    # Adapted min_sup so SPMF checks: count >= cutoff
    min_sup = (cutoff - 1e-12) / n_nonempty

    items_sorted = sorted(vocabulary if is_projected else {i for t in tx_list for i in t})
    item_to_id = {item: idx + 1 for idx, item in enumerate(items_sorted)}
    id_to_item = {idx: item for item, idx in item_to_id.items()}

    # Unique temp files per invocation
    pid = os.getpid()
    tid = time.perf_counter_ns()
    spmf_in = tmp_dir / f"spmf_in_{pid}_{tid}.txt"
    spmf_out = tmp_dir / f"spmf_out_{pid}_{tid}.txt"

    with open(spmf_in, "w") as f:
        for t in nonempty_tx:
            ids = sorted(item_to_id[i] for i in t if i in item_to_id)
            if ids:
                f.write(" ".join(map(str, ids)) + "\n")

    cmd = [str(spmf_exe), "run", "FPClose", str(spmf_in), str(spmf_out), str(min_sup)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)

    # Parse native time from SPMF stdout
    native_ms = 0.0
    for line in res.stdout.split("\n"):
        if "Total time ~" in line:
            parts = line.split("~")
            if len(parts) > 1:
                try:
                    native_ms = float(parts[1].replace("ms", "").strip())
                except ValueError:
                    pass

    # Parse closed itemsets
    closed: List[Tuple[FrozenSet[str], int]] = []
    if spmf_out.exists():
        with open(spmf_out, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("@"):
                    continue
                p = line.split("#SUP:")
                c_items = frozenset(id_to_item[int(x)] for x in p[0].strip().split() if int(x) in id_to_item)
                cnt = int(p[1].strip())
                closed.append((c_items, cnt))

    # Clean up temp files
    if spmf_in.exists():
        spmf_in.unlink()
    if spmf_out.exists():
        spmf_out.unlink()

    # Reconstruct candidate target rules
    target_closed = [(c, cnt) for c, cnt in closed if target in c]
    if not target_closed:
        return [], native_ms

    # Inverted index for fast closed lookup
    item_idx: Dict[str, List[Tuple[FrozenSet[str], int]]] = {}
    for c, cnt in closed:
        for i in c:
            item_idx.setdefault(i, []).append((c, cnt))

    def lookup_count(x_items: Tuple[str, ...]) -> int:
        if not x_items:
            return n_full
        postings = min((item_idx.get(i, []) for i in x_items), key=len, default=[])
        s_x = set(x_items)
        max_c = 0
        for c, cnt in postings:
            if cnt > max_c and s_x.issubset(c):
                max_c = cnt
        return max_c

    cnt_target = lookup_count((target,))
    if cnt_target < cutoff:
        return [], native_ms

    cand_lhs: Set[Tuple[str, ...]] = set()
    for c, cnt in target_closed:
        c_prime = [i for i in (c - {target}) if i in permitted_items]
        for k in range(1, min(4, len(c_prime) + 1)):
            for sub in itertools.combinations(c_prime, k):
                cand_lhs.add(tuple(sorted(sub)))

    reconstructed_rules: List[RuleTuple] = []
    for lhs in cand_lhs:
        if not policy_filter(lhs, target):
            continue
        ab = lookup_count((*lhs, target))
        if ab < cutoff:
            continue
        a = lookup_count(lhs)
        if a > 0:
            conf = ab / a
            lift = (ab * n_full) / (a * cnt_target)
            if conf >= 0.10 and lift >= 1.0:
                reconstructed_rules.append((lhs, target, n_full, a, cnt_target, ab))

    return reconstructed_rules, native_ms


def holm_stepdown(pvalues: np.ndarray) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    if len(p) == 0:
        return p
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum(1.0, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    result = np.empty(len(p))
    result[order] = adjusted
    return result


def canonicalize_rules(rules: List[RuleTuple]) -> List[RuleTuple]:
    return sorted(rules)


def build_stroke_validation_family(
    train_tx: List[FrozenSet[str]],
    val_tx: List[FrozenSet[str]],
    cutoff_min: int,
    max_length: int,
    confidence: float,
    lift: float
) -> Dict[Tuple[Tuple[str, ...], str], Dict[str, Any]]:
    n_train = len(train_tx)
    raw_rules, _ = mine_target_bitset(
        train_tx,
        target=STROKE_TARGET,
        allowed_items=None,
        cutoff=cutoff_min,
        max_length=max_length,
        confidence=confidence,
        lift=lift
    )
    n_val = len(val_tx)
    val_masks = build_masks(val_tx)
    mb = val_masks.get(STROKE_TARGET, 0)
    vb = mb.bit_count()

    records = []
    p_vals = []
    for lhs, rhs, n_rows, a, b, ab in raw_rules:
        ma = (1 << n_val) - 1
        for item in lhs:
            ma &= val_masks.get(item, 0)
        va = ma.bit_count()
        vab = (ma & mb).bit_count()
        if va == 0 or vb == 0:
            pv = 1.0
        else:
            pv = float(hypergeom.sf(vab - 1, n_val, vb, va))
        p_vals.append(pv)
        records.append({
            "key": (lhs, rhs),
            "va": va,
            "vb": vb,
            "vab": vab,
            "p_one_sided": pv,
            "val_conf": vab / va if va > 0 else 0.0,
            "val_lift": (vab * n_val) / (va * vb) if va > 0 and vb > 0 else 0.0,
        })

    p_adj = holm_stepdown(np.array(p_vals))
    family_map = {}
    for r, padj in zip(records, p_adj):
        r["p_holm"] = float(padj)
        family_map[r["key"]] = r
    return family_map


def main():
    parser = argparse.ArgumentParser(description="PRUNE-ARM Offline Benchmark R2 Revision 2")
    parser.add_argument("--output", type=Path, default=None, help="Output directory")
    parser.add_argument("--repeats", type=int, default=3, help="Number of timed repeats per cell/method")
    args = parser.parse_args()

    base_dir = ROOT / "reports/real_data/R2_support_closed"
    if args.output:
        out_dir = args.output.resolve()
    else:
        num = 2
        while (base_dir / f"attempt_{num:02d}").exists():
            num += 1
        out_dir = base_dir / f"attempt_{num:02d}"

    # Exclusive directory creation
    out_dir.mkdir(parents=True, exist_ok=False)
    snapshot_dir = out_dir / "source_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=False)
    rules_dir = out_dir / "rules_by_cell"
    rules_dir.mkdir(parents=True, exist_ok=False)
    tmp_scratch = out_dir / "tmp_spmf"
    tmp_scratch.mkdir(parents=True, exist_ok=False)

    stroke_src = ROOT / "data/raw/healthcare_dataset_stroke.csv"
    groceries_src = ROOT / "data/raw/groceries_transactions.csv"
    spmf_exe = ROOT / "tools/spmf_portable/SPMF.exe"
    spmf_jar = ROOT / "tools/spmf_portable/app/spmf.jar"
    runner_src = Path(__file__).resolve()

    assert stroke_src.exists()
    assert groceries_src.exists()
    assert spmf_exe.exists()

    # Save source snapshot
    shutil.copy2(runner_src, snapshot_dir / runner_src.name)
    shutil.copy2(ROOT / "scratch/test_targeted_probes.py", snapshot_dir / "test_targeted_probes.py")

    # Save INPUT_MANIFEST.json
    input_manifest = {
        "benchmark_stage": "R2_revision_2_pre_lock",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "input_files": {
            str(stroke_src.relative_to(ROOT)): {"size": stroke_src.stat().st_size, "sha256": sha256_file(stroke_src)},
            str(groceries_src.relative_to(ROOT)): {"size": groceries_src.stat().st_size, "sha256": sha256_file(groceries_src)},
            str(spmf_exe.relative_to(ROOT)): {"size": spmf_exe.stat().st_size, "sha256": sha256_file(spmf_exe)},
            str(spmf_jar.relative_to(ROOT)): {"size": spmf_jar.stat().st_size, "sha256": sha256_file(spmf_jar)},
            str(runner_src.relative_to(ROOT)): {"size": runner_src.stat().st_size, "sha256": sha256_file(runner_src)}
        }
    }
    write_json(out_dir / "INPUT_MANIFEST.json", input_manifest)

    stroke_df = pd.read_csv(stroke_src)
    groceries_baskets = load_groceries(groceries_src)
    groceries_items = sorted({i for b in groceries_baskets for i in b})

    protocol = {
        "benchmark_id": "R2_support_closed_revision_2",
        "date": "2026-10-25",
        "status": "OFFLINE_DETERMINISTIC_BENCHMARK_REV2",
        "work_order": "WORK_ORDER_R2_REVISION_2_GEMINI.md",
        "data_sources": {
            "stroke": {
                "path": str(stroke_src.relative_to(ROOT)),
                "sha256": input_manifest["input_files"][str(stroke_src.relative_to(ROOT))]["sha256"],
                "n_rows": len(stroke_df),
                "stroke_prevalence": int((stroke_df.stroke == 1).sum()),
                "seeds": STROKE_SEEDS,
                "split": "stratified 70/30 (3,577 discovery / 1,533 validation)"
            },
            "groceries": {
                "path": str(groceries_src.relative_to(ROOT)),
                "sha256": input_manifest["input_files"][str(groceries_src.relative_to(ROOT))]["sha256"],
                "n_baskets": len(groceries_baskets),
                "unique_items": len(groceries_items),
                "policy": "GR01.A (RHS=whole milk, 14 allowed items, required yogurt/curd, max_lhs=3)"
            }
        },
        "thresholds": {
            "support_levels": SUPPORT_LEVELS,
            "min_confidence": 0.10,
            "min_lift": 1.0,
            "max_length": 4,
            "primary_sigma": "0.01",
            "integer_cutoff_rule": "ceil(Decimal(sigma_str) * N)"
        },
        "methods": {
            "active_methods": METHODS,
            "timing_scope": "From encoded D + symbolic policy to materialized G; method-specific preparation included inside timer; common raw parsing outside timer."
        },
        "execution": {
            "repeats": args.repeats,
            "warmup_per_cell": 1,
            "scheduler_seed": 20261025,
            "timeout_per_invocation_sec": 60,
            "total_benchmark_timeout_sec": 1800
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "mlxtend": mlxtend.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__
        }
    }
    write_json(out_dir / "PROTOCOL.json", protocol)

    cells = []
    for seed in STROKE_SEEDS:
        for s in SUPPORT_LEVELS:
            cells.append({
                "cell_id": f"stroke_seed{seed}_s{s}",
                "domain": "stroke",
                "seed": seed,
                "sigma_str": s,
                "is_primary": (s == "0.01")
            })
    for s in SUPPORT_LEVELS:
        cells.append({
            "cell_id": f"groceries_corpus_s{s}",
            "domain": "groceries",
            "seed": None,
            "sigma_str": s,
            "is_primary": (s == "0.01")
        })

    primary_cells = [c for c in cells if c["is_primary"]]
    remaining_cells = [c for c in cells if not c["is_primary"]]
    rng_order = random.Random(20261025)
    rng_order.shuffle(remaining_cells)
    execution_order = primary_cells + remaining_cells

    write_json(out_dir / "expected_catalog.json", {
        "total_cells": len(cells),
        "primary_cells_count": len(primary_cells),
        "remaining_cells_count": len(remaining_cells),
        "execution_order": [c["cell_id"] for c in execution_order]
    })

    print(f"Pre-locked catalog with {len(cells)} cells across 7 methods (including SPMF FPClose).")

    # Pre-split Stroke partitions and hypothesis families
    stroke_data_by_seed = {}
    validation_families_by_seed = {}
    splits_meta = {}
    for seed in STROKE_SEEDS:
        train_idx, val_idx = train_test_split(
            np.arange(len(stroke_df)),
            test_size=0.3,
            random_state=seed,
            stratify=stroke_df.stroke
        )
        train_df = stroke_df.iloc[train_idx]
        val_df = stroke_df.iloc[val_idx]
        train_tx, val_tx, cuts = encode_stroke(train_df, val_df)
        stroke_data_by_seed[seed] = {
            "train_tx": train_tx,
            "val_tx": val_tx,
            "cuts": cuts,
            "n_train": len(train_tx),
            "n_val": len(val_tx),
            "stroke_count": int((train_df.stroke == 1).sum())
        }
        splits_meta[str(seed)] = {
            "train_indices": train_idx.tolist(),
            "val_indices": val_idx.tolist(),
            "quartile_cuts": cuts,
            "stroke_count_train": int((train_df.stroke == 1).sum())
        }
        cutoff_min = math.ceil(Decimal("0.001") * len(train_tx))
        family_map = build_stroke_validation_family(
            train_tx, val_tx, cutoff_min, max_length=4, confidence=0.10, lift=1.0
        )
        validation_families_by_seed[seed] = family_map

    write_json(out_dir / "split_and_encoding.json", splits_meta)

    raw_records_path = out_dir / "raw_records.jsonl"
    raw_records_file = open(raw_records_path, "w", encoding="utf-8")

    raw_records: List[Dict[str, Any]] = []
    parity_records: List[Dict[str, Any]] = []
    timing_records: List[Dict[str, Any]] = []
    support_profiles: List[Dict[str, Any]] = []
    validation_records: List[Dict[str, Any]] = []
    rules_by_cell_registry: Dict[str, List[Any]] = {}

    benchmark_start = time.perf_counter()

    try:
        for cell_idx, cell in enumerate(execution_order):
            cell_id = cell["cell_id"]
            domain = cell["domain"]
            seed = cell["seed"]
            sigma_str = cell["sigma_str"]
            sigma_val = float(sigma_str)

            if domain == "stroke":
                dataset_info = stroke_data_by_seed[seed]
                transactions = dataset_info["train_tx"]
                n_trans = dataset_info["n_train"]
                target = STROKE_TARGET
                policy_func = stroke_relevant
                is_empty_guaranteed = (math.ceil(Decimal(sigma_str) * n_trans) > dataset_info["stroke_count"])
            else:
                transactions = groceries_baskets
                n_trans = len(transactions)
                target = GROCERIES_TARGET
                policy_func = groceries_policy
                is_empty_guaranteed = False

            cutoff = math.ceil(Decimal(sigma_str) * n_trans)

            cell_method_timings: Dict[str, List[float]] = {m: [] for m in METHODS}
            cell_native_timings: Dict[str, List[float]] = {m: [] for m in METHODS}
            cell_u_sizes: Dict[str, int] = {}
            cell_t_sizes: Dict[str, int] = {}

            # Storage for parity check across all repeats: repeat -> method -> rules
            repeat_rules_map: Dict[int, Dict[str, List[RuleTuple]]] = {}

            # 1 Warmup per method
            for m in METHODS:
                t0 = time.perf_counter()
                _, aux = execute_method_rev2(domain, m, transactions, target, cutoff, n_trans, spmf_exe, tmp_scratch)
                t1 = time.perf_counter()
                rec = {
                    "cell_id": cell_id,
                    "domain": domain,
                    "seed": seed,
                    "sigma": sigma_val,
                    "cutoff": cutoff,
                    "method": m,
                    "repeat": -1,
                    "elapsed_ms": (t1 - t0) * 1000.0,
                    "native_ms": aux.get("native_ms", None),
                    "is_warmup": True
                }
                raw_records.append(rec)
                raw_records_file.write(json.dumps(rec) + "\n")
                raw_records_file.flush()

            # 3 Timed repeats
            for rep in range(args.repeats):
                methods_order = list(METHODS)
                rng_rep = random.Random(20261025 + rep * 1000 + cell_idx)
                rng_rep.shuffle(methods_order)
                repeat_rules_map[rep] = {}

                for m in methods_order:
                    t0 = time.perf_counter()
                    rules_g, aux = execute_method_rev2(domain, m, transactions, target, cutoff, n_trans, spmf_exe, tmp_scratch)
                    t1 = time.perf_counter()
                    elapsed_ms = (t1 - t0) * 1000.0
                    native_ms = aux.get("native_ms", None)

                    cell_method_timings[m].append(elapsed_ms)
                    if native_ms is not None:
                        cell_native_timings[m].append(native_ms)

                    canon_g = canonicalize_rules(rules_g)
                    repeat_rules_map[rep][m] = canon_g

                    if "u_size" in aux:
                        cell_u_sizes[m] = aux["u_size"]
                    if "t_size" in aux:
                        cell_t_sizes[m] = aux["t_size"]

                    rule_hash = sha256_text(str(canon_g))
                    rec = {
                        "cell_id": cell_id,
                        "domain": domain,
                        "seed": seed,
                        "sigma": sigma_val,
                        "cutoff": cutoff,
                        "method": m,
                        "repeat": rep,
                        "elapsed_ms": elapsed_ms,
                        "native_ms": native_ms,
                        "n_rules": len(canon_g),
                        "rule_hash": rule_hash,
                        "is_warmup": False
                    }
                    raw_records.append(rec)
                    raw_records_file.write(json.dumps(rec) + "\n")
                    raw_records_file.flush()

            # Parity check on EVERY repeat
            ref_rules = repeat_rules_map[0]["PUSH"]
            ref_hash = sha256_text(str(ref_rules))

            for rep in range(args.repeats):
                rep_ref = repeat_rules_map[rep]["PUSH"]
                for m in METHODS:
                    m_rules = repeat_rules_map[rep][m]
                    is_identical = (m_rules == rep_ref)
                    assert is_identical, f"PARITY MISMATCH in {cell_id} repeat {rep} for method {m}!"
                    parity_records.append({
                        "cell_id": cell_id,
                        "domain": domain,
                        "seed": seed,
                        "sigma": sigma_val,
                        "cutoff": cutoff,
                        "repeat": rep,
                        "method": m,
                        "n_rules": len(m_rules),
                        "rule_hash": sha256_text(str(m_rules)),
                        "is_identical_to_reference": is_identical
                    })

            # Check that all 3 repeats of each method gave identical rule sets
            for m in METHODS:
                h0 = sha256_text(str(repeat_rules_map[0][m]))
                h1 = sha256_text(str(repeat_rules_map[1][m]))
                h2 = sha256_text(str(repeat_rules_map[2][m]))
                assert h0 == h1 == h2, f"Repeat mismatch within method {m} in {cell_id}!"

            # Save canonical rules artifact for cell
            rules_by_cell_registry[cell_id] = [
                {"lhs": list(r[0]), "rhs": r[1], "N": r[2], "a": r[3], "b": r[4], "ab": r[5]}
                for r in ref_rules
            ]
            write_json(rules_dir / f"rules_{cell_id}.json", rules_by_cell_registry[cell_id])

            # Timing summary
            push_med = statistics.median(cell_method_timings["PUSH"])
            for m in METHODS:
                t_list = cell_method_timings[m]
                nat_list = cell_native_timings[m]
                med = statistics.median(t_list)
                nat_med = statistics.median(nat_list) if nat_list else None
                timing_records.append({
                    "cell_id": cell_id,
                    "domain": domain,
                    "seed": seed,
                    "sigma": sigma_val,
                    "cutoff": cutoff,
                    "method": m,
                    "n_rules": len(ref_rules),
                    "output_type": "G",
                    "median_ms": med,
                    "min_ms": min(t_list),
                    "max_ms": max(t_list),
                    "std_ms": statistics.stdev(t_list) if len(t_list) > 1 else 0.0,
                    "native_median_ms": nat_med,
                    "speedup_vs_pushdown": med / push_med if push_med > 0 else 1.0
                })

            # Support profile
            u_size = cell_u_sizes.get("POST_VERTICAL", cell_u_sizes.get("POST_FP", None))
            t_size = cell_t_sizes.get("TARGET_FILTER", None)
            g_size = len(ref_rules)
            output_red = 100.0 * (1.0 - g_size / u_size) if u_size and u_size > 0 else None

            if g_size == 0:
                empty_reason = "GUARANTEED_PREVALENCE_LIMIT" if is_empty_guaranteed else "EMPIRICAL_EMPTY"
            else:
                empty_reason = "NON_EMPTY"

            support_profiles.append({
                "cell_id": cell_id,
                "domain": domain,
                "seed": seed,
                "sigma": sigma_val,
                "cutoff": cutoff,
                "U_size": u_size,
                "T_size": t_size,
                "G_size": g_size,
                "push_median_ms": push_med,
                "postfilter_median_ms": statistics.median(cell_method_timings["POST_VERTICAL"]),
                "target_filter_median_ms": statistics.median(cell_method_timings["TARGET_FILTER"]),
                "projected_fp_median_ms": statistics.median(cell_method_timings["PROJECTED_FP"]),
                "post_fp_median_ms": statistics.median(cell_method_timings["POST_FP"]),
                "spmf_full_median_ms": statistics.median(cell_method_timings["SPMF_FPCLOSE_FULL"]),
                "spmf_proj_median_ms": statistics.median(cell_method_timings["SPMF_FPCLOSE_PROJECTED"]),
                "output_reduction_pct": output_red,
                "is_empty": (g_size == 0),
                "empty_reason": empty_reason
            })

            # Validation quality (Stroke)
            if domain == "stroke":
                family_map = validation_families_by_seed[seed]
                rule_records = [family_map.get((r[0], r[1])) for r in ref_rules if (r[0], r[1]) in family_map]
                assert len(rule_records) == len(ref_rules), f"Some rules in {cell_id} not in family!"

                eligible = [r for r in rule_records if r and r["va"] >= 20 and r["vb"] > 0]
                repeated = [r for r in eligible if r["val_lift"] >= 1.1 and r["val_conf"] >= 0.10]
                h01 = sum(1 for r in rule_records if r and r["p_holm"] <= 0.01)
                h05 = sum(1 for r in rule_records if r and r["p_holm"] <= 0.05)
                h10 = sum(1 for r in rule_records if r and r["p_holm"] <= 0.10)
                med_lift = statistics.median([r["val_lift"] for r in eligible]) if eligible else None
                med_conf = statistics.median([r["val_conf"] for r in eligible]) if eligible else None

                validation_records.append({
                    "cell_id": cell_id,
                    "seed": seed,
                    "sigma": sigma_val,
                    "cutoff": cutoff,
                    "n_rules": g_size,
                    "eligible_count": len(eligible),
                    "repeated_count": len(repeated),
                    "repeat_pct": 100.0 * len(repeated) / len(eligible) if eligible else None,
                    "median_holdout_lift": med_lift,
                    "median_holdout_conf": med_conf,
                    "holm_01_count": h01,
                    "holm_05_count": h05,
                    "holm_10_count": h10
                })

            print(f"[{cell_idx+1:02d}/42] {cell_id:26s} | cutoff={cutoff:3d} | |G|={g_size:3d} | PUSH={push_med:5.2f}ms | POST_V={statistics.median(cell_method_timings['POST_VERTICAL']):5.2f}ms | SPMF_PROJ={statistics.median(cell_method_timings['SPMF_FPCLOSE_PROJECTED']):5.2f}ms | Parity=100%")

    finally:
        raw_records_file.close()
        # Clean up scratch folder
        shutil.rmtree(tmp_scratch, ignore_errors=True)

    benchmark_elapsed = time.perf_counter() - benchmark_start

    # Subset monotonicity check
    monotonicity_records = []
    # Check for each seed in stroke
    for seed in STROKE_SEEDS:
        for i in range(len(SUPPORT_LEVELS) - 1):
            s_low = SUPPORT_LEVELS[i]
            s_high = SUPPORT_LEVELS[i + 1]
            g_low = {tuple(sorted(r["lhs"])) for r in rules_by_cell_registry[f"stroke_seed{seed}_s{s_low}"]}
            g_high = {tuple(sorted(r["lhs"])) for r in rules_by_cell_registry[f"stroke_seed{seed}_s{s_high}"]}
            is_subset = g_high.issubset(g_low)
            monotonicity_records.append({
                "domain": "stroke",
                "seed": seed,
                "sigma_low": s_low,
                "sigma_high": s_high,
                "size_low": len(g_low),
                "size_high": len(g_high),
                "is_subset": is_subset
            })
            assert is_subset, f"Monotonicity violation on stroke seed {seed}: s_high={s_high} not subset of s_low={s_low}"

    # Check for groceries
    for i in range(len(SUPPORT_LEVELS) - 1):
        s_low = SUPPORT_LEVELS[i]
        s_high = SUPPORT_LEVELS[i + 1]
        g_low = {tuple(sorted(r["lhs"])) for r in rules_by_cell_registry[f"groceries_corpus_s{s_low}"]}
        g_high = {tuple(sorted(r["lhs"])) for r in rules_by_cell_registry[f"groceries_corpus_s{s_high}"]}
        is_subset = g_high.issubset(g_low)
        monotonicity_records.append({
            "domain": "groceries",
            "seed": None,
            "sigma_low": s_low,
            "sigma_high": s_high,
            "size_low": len(g_low),
            "size_high": len(g_high),
            "is_subset": is_subset
        })
        assert is_subset, f"Monotonicity violation on groceries: s_high={s_high} not subset of s_low={s_low}"

    print("Monotonicity checks: 100% verified (G_high is subset of G_low across all cells).")

    def write_csv_table(filename: str, rows: List[Dict[str, Any]]):
        if not rows:
            return
        with open(out_dir / filename, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv_table("timing_summary.csv", timing_records)
    write_csv_table("parity.csv", parity_records)
    write_csv_table("support_profile.csv", support_profiles)
    write_csv_table("validation_summary.csv", validation_records)
    write_csv_table("monotonicity.csv", monotonicity_records)

    # RUN_STATUS.json
    run_status = {
        "status": "COMPLETE",
        "total_cells_planned": 42,
        "total_cells_completed": 42,
        "total_invocations": len(raw_records),
        "all_parity_passed": True,
        "monotonicity_passed": True,
        "closed_baseline_executed": "SPMF_FPCLOSE_PORTABLE",
        "benchmark_wall_clock_sec": benchmark_elapsed,
        "timing_summary_file": "timing_summary.csv",
        "parity_file": "parity.csv",
        "support_profile_file": "support_profile.csv",
        "validation_summary_file": "validation_summary.csv",
        "monotonicity_file": "monotonicity.csv"
    }
    write_json(out_dir / "RUN_STATUS.json", run_status)

    # OUTPUT_MANIFEST.json (excluding self-hash)
    output_manifest = {
        "benchmark_stage": "R2_revision_2_output",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "output_directory": str(out_dir.as_posix()),
        "files": {
            p.name: {"size": p.stat().st_size, "sha256": sha256_file(p)}
            for p in out_dir.iterdir()
            if p.is_file() and p.name != "OUTPUT_MANIFEST.json"
        }
    }
    write_json(out_dir / "OUTPUT_MANIFEST.json", output_manifest)

    print(f"\nR2 Revision 2 benchmark completed successfully in {benchmark_elapsed:.2f} s. Output saved to {out_dir}.")


def execute_method_rev2(
    domain: str,
    method: str,
    transactions: List[FrozenSet[str]],
    target: str,
    cutoff: int,
    n_trans: int,
    spmf_exe: Path,
    tmp_dir: Path
) -> Tuple[List[RuleTuple], Dict[str, Any]]:
    aux: Dict[str, Any] = {}

    if domain == "stroke":
        if method == "POST_VERTICAL":
            u_rules, u_size = mine_vertical_bitset(transactions, cutoff, 4, 0.10, 1.0)
            aux["u_size"] = u_size
            g_rules = [r for r in u_rules if stroke_relevant(r[0], r[1])]
            return g_rules, aux

        elif method == "PUSH":
            # Vocabulary scan included inside method preparation
            allowed_items = {i for t in transactions for i in t if stroke_allowed(i)}
            g_rules, _ = mine_target_bitset(transactions, target, allowed_items, cutoff, 4, 0.10, 1.0)
            g_rules = [r for r in g_rules if stroke_relevant(r[0], r[1])]
            return g_rules, aux

        elif method == "TARGET_FILTER":
            t_rules, t_size = mine_target_bitset(transactions, target, None, cutoff, 4, 0.10, 1.0)
            aux["t_size"] = t_size
            g_rules = [r for r in t_rules if stroke_relevant(r[0], r[1])]
            return g_rules, aux

        elif method == "POST_FP":
            u_rules, u_size = mine_fpgrowth_unconstrained(transactions, cutoff, 4, 0.10, 1.0)
            aux["u_size"] = u_size
            g_rules = [r for r in u_rules if stroke_relevant(r[0], r[1])]
            return g_rules, aux

        elif method == "PROJECTED_FP":
            allowed_items = {i for t in transactions for i in t if stroke_allowed(i)}
            g_rules, _ = mine_fpgrowth_projected(transactions, target, allowed_items, cutoff, 4, 0.10, 1.0)
            g_rules = [r for r in g_rules if stroke_relevant(r[0], r[1])]
            return g_rules, aux

        elif method == "SPMF_FPCLOSE_FULL":
            all_items = {i for t in transactions for i in t}
            allowed_items = {i for t in transactions for i in t if stroke_allowed(i)}
            g_rules, native_ms = run_spmf_fpclose(
                spmf_exe, transactions, cutoff, n_trans, target, all_items, allowed_items, stroke_relevant, tmp_dir, is_projected=False
            )
            aux["native_ms"] = native_ms
            return g_rules, aux

        elif method == "SPMF_FPCLOSE_PROJECTED":
            allowed_items = {i for t in transactions for i in t if stroke_allowed(i)}
            permitted = allowed_items | {target}
            g_rules, native_ms = run_spmf_fpclose(
                spmf_exe, transactions, cutoff, n_trans, target, permitted, allowed_items, stroke_relevant, tmp_dir, is_projected=True
            )
            aux["native_ms"] = native_ms
            return g_rules, aux

    elif domain == "groceries":
        if method == "POST_VERTICAL":
            u_rules, u_size = mine_vertical_bitset(transactions, cutoff, 4, 0.10, 1.0)
            aux["u_size"] = u_size
            g_rules = [r for r in u_rules if groceries_policy(r[0], r[1])]
            return g_rules, aux

        elif method == "PUSH":
            allowed_items = set(GROCERIES_PERMITTED)
            t_rules, _ = mine_target_bitset(transactions, target, allowed_items, cutoff, 4, 0.10, 1.0)
            g_rules = [r for r in t_rules if groceries_policy(r[0], r[1])]
            return g_rules, aux

        elif method == "TARGET_FILTER":
            t_rules, t_size = mine_target_bitset(transactions, target, None, cutoff, 4, 0.10, 1.0)
            aux["t_size"] = t_size
            g_rules = [r for r in t_rules if groceries_policy(r[0], r[1])]
            return g_rules, aux

        elif method == "POST_FP":
            u_rules, u_size = mine_fpgrowth_unconstrained(transactions, cutoff, 4, 0.10, 1.0)
            aux["u_size"] = u_size
            g_rules = [r for r in u_rules if groceries_policy(r[0], r[1])]
            return g_rules, aux

        elif method == "PROJECTED_FP":
            allowed_items = set(GROCERIES_PERMITTED)
            t_rules, _ = mine_fpgrowth_projected(transactions, target, allowed_items, cutoff, 4, 0.10, 1.0)
            g_rules = [r for r in t_rules if groceries_policy(r[0], r[1])]
            return g_rules, aux

        elif method == "SPMF_FPCLOSE_FULL":
            all_items = {i for t in transactions for i in t}
            allowed_items = set(GROCERIES_PERMITTED)
            g_rules, native_ms = run_spmf_fpclose(
                spmf_exe, transactions, cutoff, n_trans, target, all_items, allowed_items, groceries_policy, tmp_dir, is_projected=False
            )
            aux["native_ms"] = native_ms
            return g_rules, aux

        elif method == "SPMF_FPCLOSE_PROJECTED":
            allowed_items = set(GROCERIES_PERMITTED)
            permitted = allowed_items | {target}
            g_rules, native_ms = run_spmf_fpclose(
                spmf_exe, transactions, cutoff, n_trans, target, permitted, allowed_items, groceries_policy, tmp_dir, is_projected=True
            )
            aux["native_ms"] = native_ms
            return g_rules, aux

    raise ValueError(f"Unknown domain={domain}, method={method}")


if __name__ == "__main__":
    main()
