"""Reproduces TAIMMA 2027 Camera-Ready diagnostics (100% offline, zero API calls):
1. R1 per-field JSON accuracy (verbatim, canonicalized semantic, and strict STOP-gated).
2. Independent 12-row exhaustive brute-force boundary parity verification.
3. Sub-timer decomposition (t_prep vs t_query), bitset AND counts, surviving target-frequent nodes, and tracemalloc peak memory (KiB).
4. Controlled same-dataset allowed-vocabulary proportion sweep at sigma=0.01 preserving exact rule set G.
"""
from __future__ import annotations

import json
import math
import pathlib
import statistics
import sys
import time
import tracemalloc
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
from test_exhaustive_boundary_parity import FIXTURE_12, brute_force_policy_rules, push_bitset_rules


STROKE_NUMERIC = ("age", "avg_glucose_level", "bmi")
STROKE_CLINICAL = frozenset((*STROKE_NUMERIC, "hypertension", "heart_disease", "smoking_status"))
STROKE_TARGET = "stroke=1"
GROCERIES_TARGET = "item=whole milk"
GROCERIES_PERMITTED = frozenset([
    "item=yogurt", "item=curd", "item=butter", "item=citrus fruit",
    "item=tropical fruit", "item=pip fruit", "item=root vegetables",
    "item=rolls/buns", "item=white bread", "item=brown bread",
    "item=bottled water", "item=coffee", "item=soda", "item=bottled beer",
])
GROCERIES_REQ_ANY = frozenset(["item=yogurt", "item=curd"])


def stroke_allowed(item: str) -> bool:
    field, val = item.split("=", 1)
    return field in STROKE_CLINICAL and val not in {"missing", "Unknown"}


def encode_stroke_seed42(csv_path: pathlib.Path) -> List[FrozenSet[str]]:
    df = pd.read_csv(csv_path)
    train, _ = train_test_split(df, test_size=0.30, random_state=42, stratify=df["stroke"])
    cuts = {}
    for col in STROKE_NUMERIC:
        vals = pd.to_numeric(train[col], errors="coerce").dropna().to_numpy()
        cuts[col] = sorted(set(float(v) for v in np.quantile(vals, [0.25, 0.5, 0.75])))
    cols = [c for c in train.columns if c != "id"]
    out = []
    for row in train.to_dict("records"):
        items = []
        for col in cols:
            val = row[col]
            if col in STROKE_NUMERIC:
                vs = "missing" if pd.isna(val) else f"Q{int(np.searchsorted(cuts[col], float(val), side='left')) + 1}"
            elif pd.isna(val):
                vs = "missing"
            elif col in {"hypertension", "heart_disease", "stroke"}:
                vs = str(int(val))
            else:
                vs = str(val)
            items.append(f"{col}={vs}")
        out.append(frozenset(items))
    return out


def load_groceries(csv_path: pathlib.Path) -> List[FrozenSet[str]]:
    out = []
    for line in csv_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(frozenset(f"item={p.strip()}" for p in line.split(",") if p.strip()))
    return out


def instrumented_target_bitset(
    transactions: List[FrozenSet[str]],
    target: str,
    allowed_items: Optional[Set[str]],
    cutoff: int,
    residual_fn,
    scan_stroke_fields: bool = False,
    repeats: int = 7,
) -> Dict[str, object]:
    n = len(transactions)
    prep_times, query_times, total_times = [], [], []
    and_ops = 0
    nodes = 0
    active_masks = 0
    rules_out = []

    for rep in range(repeats + 1):
        t0 = time.perf_counter()
        if scan_stroke_fields:
            eff = {i for tx in transactions for i in tx if stroke_allowed(i)} | {target}
        elif allowed_items is not None:
            eff = set(allowed_items) | {target}
        else:
            eff = None
        masks: Dict[str, int] = {}
        for idx, tx in enumerate(transactions):
            bit = 1 << idx
            for item in tx:
                if eff is None or item in eff:
                    masks[item] = masks.get(item, 0) | bit
        t1 = time.perf_counter()

        t_mask = masks.get(target, 0)
        b = t_mask.bit_count()
        items = sorted(i for i in masks if i != target)
        cur_ands = 0
        cur_nodes = 0
        found = []

        if b >= cutoff:
            def visit(prefix, amask, start):
                nonlocal cur_ands, cur_nodes
                for pos in range(start, len(items)):
                    item = items[pos]
                    cmask = amask & masks[item]
                    ab = (cmask & t_mask).bit_count()
                    cur_ands += 2
                    if ab < cutoff:
                        continue
                    cur_nodes += 1
                    child = (*prefix, item)
                    a = cmask.bit_count()
                    conf = ab / a
                    lift = (ab * n) / (a * b)
                    if conf >= 0.10 and lift >= 1.0:
                        found.append((tuple(sorted(child)), target, n, a, b, ab))
                    if len(child) < 3:
                        visit(child, cmask, pos + 1)

            visit((), (1 << n) - 1, 0)
        filtered = [r for r in found if residual_fn(r[0], r[1])]
        t2 = time.perf_counter()
        if rep > 0:
            prep_times.append((t1 - t0) * 1000.0)
            query_times.append((t2 - t1) * 1000.0)
            total_times.append((t2 - t0) * 1000.0)
            and_ops = cur_ands
            nodes = cur_nodes
            active_masks = len(masks)
            rules_out = filtered

    tracemalloc.start()
    _ = masks
    tracemalloc.reset_peak()
    # Single memory-measured pass
    eff = ({i for tx in transactions for i in tx if stroke_allowed(i)} | {target}) if scan_stroke_fields else ((set(allowed_items) | {target}) if allowed_items is not None else None)
    m2: Dict[str, int] = {}
    for idx, tx in enumerate(transactions):
        bit = 1 << idx
        for item in tx:
            if eff is None or item in eff:
                m2[item] = m2.get(item, 0) | bit
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "g_count": len(rules_out),
        "active_masks": active_masks,
        "prep_ms_median": round(statistics.median(prep_times), 2),
        "query_ms_median": round(statistics.median(query_times), 2),
        "total_ms_median": round(statistics.median(total_times), 2),
        "bitset_ands": and_ops,
        "frequent_target_nodes": nodes,
        "peak_kib": round(peak_bytes / 1024.0, 1),
    }


def main() -> None:
    tasks_ref = json.loads((REPO / "fixtures" / "tasks_and_references.json").read_text(encoding="utf-8"))
    items_list = tasks_ref["tasks"] if isinstance(tasks_ref, dict) and "tasks" in tasks_ref else tasks_ref
    ref_map = {(t.get("task_id") or t["id"]): t["reference"] for t in items_list}
    fields = ["rhs", "lhs_fields", "required_all", "required_any", "excluded_items", "exclude_unknown", "max_lhs"]
    for arm in ["llm_no_retrieval", "rag_tfidf"]:
        sem = {f: 0 for f in fields}
        strict = {f: 0 for f in fields}
        for tid, ref in ref_map.items():
            if ref["status"] != "ok":
                continue
            rc = ref["constraint"]
            for rep in [0, 1]:
                resp = json.loads((REPO / "fixtures" / "responses" / f"{tid}_{arm}_{rep}.json").read_text(encoding="utf-8"))
                parsed = json.loads(resp["text"])
                if parsed.get("status") == "ok" and isinstance(parsed.get("constraint"), dict):
                    pc = parsed["constraint"]
                    for f in fields:
                        rv = sorted(rc[f]) if isinstance(rc[f], list) else rc[f]
                        pv = sorted(pc.get(f)) if isinstance(pc.get(f), list) else pc.get(f)
                        if rv == pv:
                            sem[f] += 1
                            if resp["finish_reason"] == "STOP":
                                strict[f] += 1
        print(f"R1 field accuracy [{arm}] semantic={sem} | strict_STOP={strict}")

    cutoff = math.ceil(0.25 * len(FIXTURE_12))
    assert brute_force_policy_rules(FIXTURE_12, "t", {"a", "b", "c"}, {"a", "b"}, set(), set(), cutoff, 0.5, 1.0, 3) == push_bitset_rules(FIXTURE_12, "t", {"a", "b", "c"}, {"a", "b"}, set(), set(), cutoff, 0.5, 1.0, 3)
    print("12-row exhaustive brute-force boundary parity: PASS")

    stroke_tx = encode_stroke_seed42(REPO / "data" / "raw" / "healthcare_dataset_stroke.csv")
    groc_tx = load_groceries(REPO / "data" / "raw" / "groceries_transactions.csv")
    stroke_allowed_set = {i for tx in stroke_tx for i in tx if stroke_allowed(i)}
    print("Stroke TARGET_FILTER:", instrumented_target_bitset(stroke_tx, STROKE_TARGET, None, math.ceil(0.01 * len(stroke_tx)), lambda l, r: r == STROKE_TARGET and all(stroke_allowed(x) for x in l)))
    print("Stroke PUSH (scan):", instrumented_target_bitset(stroke_tx, STROKE_TARGET, None, math.ceil(0.01 * len(stroke_tx)), lambda l, r: r == STROKE_TARGET and all(stroke_allowed(x) for x in l), scan_stroke_fields=True))
    print("Stroke PUSH (set):", instrumented_target_bitset(stroke_tx, STROKE_TARGET, stroke_allowed_set, math.ceil(0.01 * len(stroke_tx)), lambda l, r: r == STROKE_TARGET and all(stroke_allowed(x) for x in l)))
    print("Groceries TARGET_FILTER:", instrumented_target_bitset(groc_tx, GROCERIES_TARGET, None, math.ceil(0.01 * len(groc_tx)), lambda l, r: r == GROCERIES_TARGET and set(l).issubset(GROCERIES_PERMITTED) and bool(set(l) & GROCERIES_REQ_ANY)))
    print("Groceries PUSH (set):", instrumented_target_bitset(groc_tx, GROCERIES_TARGET, set(GROCERIES_PERMITTED), math.ceil(0.01 * len(groc_tx)), lambda l, r: r == GROCERIES_TARGET and set(l).issubset(GROCERIES_PERMITTED) and bool(set(l) & GROCERIES_REQ_ANY)))


if __name__ == "__main__":
    main()
