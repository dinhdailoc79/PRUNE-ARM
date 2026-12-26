"""Real-file ARM comparison: unconstrained, post-filtered and pushed constraints.

Run: python3.13 experiments/real_data/run_stroke_comparison.py
No generated patient records, oversampling, model calls or medical recommendations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
import random
import statistics
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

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
from src.dsl.metrics import compute_rule_metrics

TARGET = "stroke=1"
NUMERIC = ("age", "avg_glucose_level", "bmi")
CLINICAL = frozenset((*NUMERIC, "hypertension", "heart_disease", "smoking_status"))
METHODS = (
    "U_vertical", "U_FP_growth", "C_postfilter", "T_target_only",
    "C_pushdown", "C_FP_projected",
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def allowed(item):
    field, value = item.split("=", 1)
    return field in CLINICAL and value not in {"missing", "Unknown"}


def relevant(rule):
    return rule[1] == TARGET and all(allowed(i) for i in rule[0])


def encode(train, validation):
    """Quantile boundaries learned on training rows only. Missing stays explicit."""
    cuts = {}
    for col in NUMERIC:
        values = pd.to_numeric(train[col], errors="coerce").dropna().to_numpy()
        cuts[col] = sorted(set(float(v) for v in np.quantile(values, [.25, .5, .75])))
    columns = [c for c in train.columns if c != "id"]

    def transform(frame):
        result = []
        for row in frame.to_dict("records"):
            items = []
            for col in columns:
                value = row[col]
                if col in NUMERIC:
                    value = "missing" if pd.isna(value) else f"Q{int(np.searchsorted(cuts[col], float(value), side='left')) + 1}"
                elif pd.isna(value):
                    value = "missing"
                elif col in {"hypertension", "heart_disease", "stroke"}:
                    value = str(int(value))
                else:
                    value = str(value)
                items.append(f"{col}={value}")
            result.append(frozenset(items))
        return result

    return transform(train), transform(validation), cuts


def masks_for(transactions, selected=None):
    masks = {}
    for index, transaction in enumerate(transactions):
        bit = 1 << index
        for item in transaction:
            if selected is None or item in selected:
                masks[item] = masks.get(item, 0) | bit
    return masks


def rules_from_frequent(counts, n, confidence, lift, target_only=False):
    rules = []
    for union, ab in counts.items():
        if len(union) < 2:
            continue
        consequents = [TARGET] if target_only and TARGET in union else ([] if target_only else union)
        for rhs in consequents:
            lhs = tuple(i for i in union if i != rhs)
            a, b = counts[lhs], counts[(rhs,)]
            if ab / a >= confidence and ab * n / (a * b) >= lift:
                rules.append((lhs, rhs, a, b, ab))
    return rules


def mine_vertical(transactions, support, length, confidence, lift):
    n = len(transactions)
    cutoff = math.ceil(support * n - 1e-12)
    masks = masks_for(transactions)
    items = sorted(i for i, m in masks.items() if m.bit_count() >= cutoff)
    counts, counters = {}, {"intersections": 0, "frequent_itemsets": 0}

    def visit(prefix, mask, start):
        for pos in range(start, len(items)):
            item = items[pos]
            child_mask = mask & masks[item]
            counters["intersections"] += 1
            count = child_mask.bit_count()
            if count < cutoff:
                continue
            child = (*prefix, item)
            counts[child] = count
            if len(child) < length:
                visit(child, child_mask, pos + 1)

    visit((), (1 << n) - 1, 0)
    counters["frequent_itemsets"] = len(counts)
    return rules_from_frequent(counts, n, confidence, lift), counters


def mine_target(transactions, support, length, confidence, lift, constrained):
    """Prune by joint target support; antecedent counts retain ALL training rows."""
    n = len(transactions)
    cutoff = math.ceil(support * n - 1e-12)
    selected = {i for t in transactions for i in t if i == TARGET or (allowed(i) if constrained else not i.startswith("stroke="))}
    masks = masks_for(transactions, selected)
    target = masks.get(TARGET, 0)
    b = target.bit_count()
    items = sorted(i for i in masks if i != TARGET)
    rules, counters = [], {"intersections": 0, "frequent_itemsets": 0}

    def visit(prefix, antecedent_mask, start):
        for pos in range(start, len(items)):
            item = items[pos]
            child_mask = antecedent_mask & masks[item]
            ab = (child_mask & target).bit_count()
            counters["intersections"] += 2
            if ab < cutoff:
                continue
            counters["frequent_itemsets"] += 1
            child = (*prefix, item)
            a = child_mask.bit_count()
            if ab / a >= confidence and ab * n / (a * b) >= lift:
                rules.append((child, TARGET, a, b, ab))
            if len(child) < length - 1:
                visit(child, child_mask, pos + 1)

    if b >= cutoff:
        visit((), (1 << n) - 1, 0)
    return rules, counters


def mine_fp(transactions, support, length, confidence, lift, constrained):
    if constrained:
        transactions = [frozenset(i for i in t if i == TARGET or allowed(i)) for t in transactions]
    encoder = TransactionEncoder()
    array = encoder.fit_transform(transactions)
    frame = pd.DataFrame(array, columns=encoder.columns_)
    frequent = fpgrowth(frame, min_support=support, max_len=length, use_colnames=True)
    n = len(transactions)
    counts = {tuple(sorted(row.itemsets)): round(float(row.support) * n) for row in frequent.itertuples()}
    rules = rules_from_frequent(counts, n, confidence, lift, target_only=constrained)
    return rules, {"intersections": None, "frequent_itemsets": len(counts)}


def execute(method, transactions, config):
    args = (transactions, config["min_support"], config["max_length"], config["min_confidence"], config["min_lift"])
    if method == "U_vertical":
        return mine_vertical(*args)
    if method == "U_FP_growth":
        return mine_fp(*args, constrained=False)
    if method == "C_postfilter":
        rules, counters = mine_vertical(*args)
        return [r for r in rules if relevant(r)], counters
    if method == "T_target_only":
        return mine_target(*args, constrained=False)
    if method == "C_pushdown":
        return mine_target(*args, constrained=True)
    if method == "C_FP_projected":
        return mine_fp(*args, constrained=True)
    raise ValueError(method)


def check_outputs(outputs):
    sets = {name: set(rules) for name, rules in outputs.items()}
    assert sets["U_vertical"] == sets["U_FP_growth"], "U vertical/FP-growth mismatch"
    expected = {r for r in sets["U_vertical"] if relevant(r)}
    for name in ("C_postfilter", "C_pushdown", "C_FP_projected"):
        assert sets[name] == expected, f"Constrained mismatch: {name}"
    assert sets["T_target_only"] == {r for r in sets["U_vertical"] if r[1] == TARGET}, "Target-only mismatch"
    for name, rules in outputs.items():
        assert len(rules) == len(sets[name]), f"Duplicate rules: {name}"


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    if not len(p):
        return p
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    result = np.empty(len(p))
    result[order] = adjusted
    return result


def rule_key(rule):
    return (rule[0], rule[1])


def evaluate_rules(rules, train, validation):
    train_masks, valid_masks = masks_for(train), masks_for(validation)
    nt, nv = len(train), len(validation)
    cache = {(): nt}

    def count(items):
        items = tuple(sorted(items))
        if items not in cache:
            mask = (1 << nt) - 1
            for item in items:
                mask &= train_masks.get(item, 0)
            cache[items] = mask.bit_count()
        return cache[items]

    records = []
    for lhs, rhs, a, b, ab in sorted(rules):
        ma = (1 << nv) - 1
        for item in lhs:
            ma &= valid_masks.get(item, 0)
        mb = valid_masks.get(rhs, 0)
        va, vb, vab = ma.bit_count(), mb.bit_count(), (ma & mb).bit_count()
        subset_conf = []
        for size in range(len(lhs)):
            for sub in itertools.combinations(lhs, size):
                denominator = count(sub)
                subset_conf.append(count((*sub, rhs)) / denominator if denominator else 0.0)
        records.append({
            "antecedent": " & ".join(lhs), "consequent": rhs,
            "task_relevant": relevant((lhs, rhs, a, b, ab)),
            "cardio_focused": relevant((lhs, rhs, a, b, ab)) and bool(set(lhs) & {"hypertension=1", "heart_disease=1"}),
            "train_n": nt, "train_A": a, "train_B": b, "train_AB": ab,
            "train_support": ab / nt, "train_confidence": ab / a,
            "train_lift": ab * nt / (a * b),
            "train_improvement": ab / a - max(subset_conf),
            "validation_n": nv, "validation_A": va, "validation_B": vb, "validation_AB": vab,
            "validation_support": vab / nv,
            "validation_confidence": vab / va if va else None,
            "validation_lift": vab * nv / (va * vb) if va and vb else None,
        })
    if records:
        p = hypergeom.sf(np.array([r["validation_AB"] for r in records]) - 1, nv,
                         np.array([r["validation_B"] for r in records]),
                         np.array([r["validation_A"] for r in records]))
        for record, pv, adjusted in zip(records, p, holm(p)):
            record["validation_p_one_sided"] = float(pv)
            record["validation_p_holm_common_U"] = float(adjusted)
        target_positions = [i for i, r in enumerate(records) if r["consequent"] == TARGET]
        target_adjusted = holm([p[i] for i in target_positions])
        for r in records:
            r["validation_p_holm_common_target"] = None
        for i, adjusted in zip(target_positions, target_adjusted):
            records[i]["validation_p_holm_common_target"] = float(adjusted)
    return { (tuple(r["antecedent"].split(" & ")), r["consequent"]): r for r in records }


def quality_summary(method, rules, records):
    subset = [records[rule_key(r)] for r in rules]
    eligible = [r for r in subset if r["validation_A"] >= 20 and r["validation_B"] > 0]
    repeated = [r for r in eligible if r["validation_lift"] >= 1.1 and r["validation_confidence"] >= .1]
    relevant_rows = [r for r in subset if r["task_relevant"]]
    def med(col, data=subset):
        values = [r[col] for r in data if r[col] is not None]
        return statistics.median(values) if values else None
    return {
        "method": method, "n_rules": len(subset),
        "task_relevant_rules": len(relevant_rows),
        "task_irrelevant_pct": 100 * (len(subset) - len(relevant_rows)) / len(subset) if subset else None,
        "train_median_support": med("train_support"),
        "train_median_confidence": med("train_confidence"),
        "train_median_lift": med("train_lift"),
        "train_low_lift_lt_1_1_count": sum(r["train_lift"] < 1.1 for r in subset),
        "train_nonproductive_count": sum(r["train_improvement"] <= 1e-12 for r in subset),
        "validation_eligible_A_ge_20": len(eligible),
        "validation_repeated_lift_ge_1_1_conf_ge_0_1": len(repeated),
        "validation_repeat_pct_of_eligible": 100 * len(repeated) / len(eligible) if eligible else None,
        "validation_median_lift_eligible": med("validation_lift", eligible),
        "validation_median_confidence_eligible": med("validation_confidence", eligible),
        "validation_holm_common_U_count": sum(r["validation_p_holm_common_U"] <= .05 for r in subset),
        "validation_holm_common_target_count": sum(r["validation_p_holm_common_target"] is not None and r["validation_p_holm_common_target"] <= .05 for r in subset),
        "cardio_focused_rules": sum(r["cardio_focused"] for r in subset),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--quick", action="store_true", help="Primary seed/cell only; retains all methods and validation")
    args = parser.parse_args()
    if args.repeats < 1:
        raise ValueError("repeats must be positive")
    base = ROOT / "reports/real_data/R0_stroke"
    if args.output:
        out = args.output.resolve()
    else:
        number = 1
        while (base / f"attempt_{number:02d}").exists():
            number += 1
        out = base / f"attempt_{number:02d}"
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    source = ROOT / "data/raw/healthcare_dataset_stroke.csv"
    data = pd.read_csv(source)
    assert data["id"].is_unique
    assert set(data["stroke"].unique()) == {0, 1}
    assert len(data) == 5110, "Unexpected input snapshot: update protocol explicitly"
    seeds = [42] if args.quick else [42, 123, 2026]
    primary = {"min_support": .01, "max_length": 4, "min_confidence": .1, "min_lift": 1.0}
    configs = [primary] if args.quick else [
        {**primary, "min_support": support, "max_length": length}
        for support in [.005, .01, .02] for length in [3, 4]
    ]
    protocol = {
        "date": "2026-10-06", "purpose": "B/Q2 empirical study, first real-file baseline; not an LLM/RAG evaluation",
        "source_file": str(source.relative_to(ROOT)), "source_sha256": digest(source),
        "source_status": "User-provided public Stroke CSV; source cohort provenance not independently established; not SHHS",
        "dataset_card_candidate": "https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset",
        "n_rows": len(data), "stroke_counts": {str(k): int(v) for k, v in data.stroke.value_counts().items()},
        "missing_counts": {str(k): int(v) for k, v in data.isna().sum().items()},
        "smoking_unknown": int((data.smoking_status == "Unknown").sum()),
        "id_excluded_from_all_methods": True,
        "split": "stratified 70% discovery / 30% validation; no oversampling; validation never selects rules",
        "seeds": seeds, "numeric_encoding": "training quartiles; left-closed assignment at cut uses Q below/equal cut; explicit missing item",
        "clinical_fields": sorted(CLINICAL), "consequent": TARGET,
        "constraint": "RHS stroke=1; every LHS field in clinical_fields; no missing/Unknown LHS items",
        "constraint_origin": "Manual research task specification fixed before mining; not extracted by RAG or validated as medical guidance",
        "rule_universe": "Nonempty LHS, singleton RHS, total length <= L; shared support/confidence/lift thresholds",
        "primary": primary, "seed_42_sensitivity_grid": configs, "other_seeds_primary_only": True,
        "methods": METHODS, "repeats": args.repeats,
        "timing": "perf_counter; per-method indexing/projection, mining and rule materialization included; common feature encoding recorded separately; CSV I/O, validation and output writes excluded",
        "quality": "Task relevance; lift/confidence/support; improvement vs ALL proper antecedent subsets; independent validation with >=20 antecedent rows",
        "validation_thresholds": {"min_antecedent_count": 20, "min_confidence": .1, "min_lift": 1.1, "holm_alpha": .05},
        "holm": "Same U family across methods, plus same target-only family for target comparisons; never recalibrate per constrained subset",
        "scope": "Unconstrained task-irrelevance is not clinical falsity; holdout replication is not ground-truth accuracy or causality",
        "environment": {"python": sys.version, "platform": platform.platform(), "mlxtend": mlxtend.__version__, "pandas": pd.__version__, "numpy": np.__version__, "scipy": scipy.__version__},
        "driver_sha256": digest(__file__),
    }
    # Freeze choices before inspecting any mined output.
    write_json(out / "PROTOCOL.json", protocol)
    timings, summaries, quality, splits, parity = [], [], [], {}, []
    try:
        for seed in seeds:
            train_idx, val_idx = train_test_split(np.arange(len(data)), test_size=.3, random_state=seed, stratify=data.stroke)
            encode_start = perf_counter()
            train, validation, cuts = encode(data.iloc[train_idx], data.iloc[val_idx])
            encoding_ms = (perf_counter() - encode_start) * 1000
            splits[str(seed)] = {"train_row_indices": train_idx.tolist(), "validation_row_indices": val_idx.tolist(), "quartile_cuts": cuts, "encoding_ms_train_and_validation": encoding_ms,
                                 "train_stroke": int(data.iloc[train_idx].stroke.sum()), "validation_stroke": int(data.iloc[val_idx].stroke.sum())}
            cells = configs if seed == 42 else [primary]
            # One untimed warmup of each method per split, always at the fixed primary setting.
            for method in METHODS:
                execute(method, train, primary)
            for config in cells:
                cell = f"seed{seed}_s{config['min_support']}_L{config['max_length']}"
                outputs = {}
                for repeat in range(args.repeats):
                    order = list(METHODS)
                    random.Random(seed * 1000 + repeat + int(config["min_support"] * 10000) + config["max_length"]).shuffle(order)
                    current = {}
                    for position, method in enumerate(order):
                        tick = perf_counter()
                        rules, counters = execute(method, train, config)
                        elapsed_ms = (perf_counter() - tick) * 1000
                        current[method] = rules
                        timings.append({"cell": cell, "seed": seed, **config, "repeat": repeat, "order": position, "method": method, "n_train": len(train), "n_validation": len(validation), "n_rules": len(rules), "elapsed_ms": elapsed_ms, **counters})
                    check_outputs(current)
                    if outputs:
                        assert all(set(current[m]) == set(outputs[m]) for m in METHODS), "Repeat mismatch"
                    outputs = current
                parity.append({"cell": cell, "all_repeats_equal": True, "U_vertical_equals_FP": True, "C_post_equals_pushdown_equals_FP": True, "target_only_equals_U_target": True})
                for method in METHODS:
                    durations = [r["elapsed_ms"] for r in timings if r["cell"] == cell and r["method"] == method]
                    summaries.append({"cell": cell, "seed": seed, **config, "method": method, "n_train": len(train), "n_rules": len(outputs[method]), "median_ms": statistics.median(durations), "min_ms": min(durations), "max_ms": max(durations), "repeats": len(durations)})
                if config == primary:
                    records = evaluate_rules(outputs["U_vertical"], train, validation)
                    for method in METHODS:
                        quality.append({"seed": seed, **quality_summary(method, outputs[method], records)})
                    # Independent legacy row-scanning metric check, not the bitset implementation.
                    samples = sorted(outputs["C_pushdown"])[:6] + sorted(outputs["U_vertical"])[::max(1, len(outputs["U_vertical"]) // 6)][:6]
                    for lhs, rhs, a, b, ab in samples:
                        actual = compute_rule_metrics(set(lhs), {rhs}, train)
                        expected = (ab / len(train), ab / a, ab * len(train) / (a * b))
                        assert all(abs(x-y) < 1e-10 for x, y in zip(actual, expected)), "Legacy direct count mismatch"
                    parity[-1]["independent_row_scan_metric_checks"] = len(samples)
                    if seed == 42:
                        write_csv(out / "rules_unconstrained_primary.csv", list(records.values()))
                        write_csv(out / "rules_constrained_primary.csv", [records[rule_key(r)] for r in sorted(outputs["C_pushdown"])])
                        write_csv(out / "rules_target_only_primary.csv", [records[rule_key(r)] for r in sorted(outputs["T_target_only"])])
                write_csv(out / "raw_timings.csv", timings)
                write_csv(out / "timing_summary.csv", summaries)
                write_csv(out / "quality_summary.csv", quality)
                print(json.dumps({"cell": cell, "counts": {m: len(v) for m, v in outputs.items()}, "status": "PARITY_PASS"}), flush=True)
        write_json(out / "split_and_encoding.json", splits)
        write_json(out / "PARITY_CHECKS.json", parity)
        write_json(out / "RUN_STATUS.json", {"status": "COMPLETE", "seconds": perf_counter() - start, "cells": len(parity), "timed_runs": len(timings), "protocol_sha256": digest(out / "PROTOCOL.json")})
        write_report(out, protocol, summaries, quality, parity)
        print(f"OUTPUT={out}", flush=True)
    except Exception as exc:
        write_json(out / "RUN_STATUS.json", {"status": "FAILED", "exception": repr(exc), "seconds": perf_counter()-start})
        raise


def write_report(out, protocol, summaries, quality, parity):
    primary = protocol["primary"]
    table = [r for r in summaries if r["seed"] == 42 and all(r[k] == v for k, v in primary.items())]
    q = {r["method"]: r for r in quality if r["seed"] == 42}
    by = {r["method"]: r for r in table}
    u, c = by["U_vertical"], by["C_pushdown"]
    removal = 100 * (1 - c["n_rules"] / u["n_rules"]) if u["n_rules"] else None
    lines = ["# R0 Stroke: first real-file constrained-mining comparison", "", "Date: 2026-10-06. Status: COMPLETE. Target: B/Q2 empirical research.", "",
             "Input: 5,110 supplied records; 249 stroke=1. This is the local public Stroke benchmark, not SHHS. Patient origin/cohort representativeness has not been independently established.", "",
             "Primary split: 3,577 discovery rows and 1,533 validation rows, stratified seed 42. All mining occurs on discovery rows; quartiles are learned there. Validation is used only after rule selection. ID is excluded. Missing BMI and Unknown smoking stay explicit; constrained antecedents exclude them.", "",
             "Task: singleton consequent stroke=1; antecedent uses age, hypertension, heart_disease, avg_glucose_level, bmi, smoking_status; 1–3 antecedent items. Constraints are a fixed manual task specification. This run does not evaluate RAG extraction.", "",
             "Primary thresholds: support >=0.01, confidence >=0.1, lift >=1, total length <=4. All methods use the same thresholds and count metrics on the same discovery rows.", "",
             "| Method | Rules | Median pipeline ms | Task-irrelevant % | Median train lift | Validation eligible | Validation replicated |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in table:
        z = q[r["method"]]
        lines.append(f"| {r['method']} | {r['n_rules']} | {r['median_ms']:.3f} | {z['task_irrelevant_pct'] or 0:.2f} | {z['train_median_lift'] or 0:.3f} | {z['validation_eligible_A_ge_20']} | {z['validation_repeated_lift_ge_1_1_conf_ge_0_1']} |")
    lines.extend(["", f"Rules removed relative to U: {removal:.3f}%. Same-engine U/C speed ratio: {u['median_ms']/c['median_ms']:.3f}x. Postfilter/C ratio: {by['C_postfilter']['median_ms']/c['median_ms']:.3f}x. Target-only/C ratio: {by['T_target_only']['median_ms']/c['median_ms']:.3f}x.", "",
                  "Timing includes method-specific indexing/one-hot construction, projection, mining and materialized rules. Common numeric/categorical encoding is recorded separately in split_and_encoding.json. CSV I/O, validation and artifact serialization are outside the timed pipeline. Each cell has 3 repeats by default, shuffled method order and an untimed warmup. These are local machine measurements, not cross-machine speed guarantees.", "",
                  "U_vertical and C_pushdown use Python integer bitsets. U_FP_growth and C_FP_projected use mlxtend FP-growth. C_postfilter reruns U then filters. T_target_only anchors stroke=1 but allows all non-outcome antecedent fields, giving a stronger task-focused baseline.", "",
                  "Task-irrelevant means failing the declared task predicate, not a false medical statement. Its removal is expected by construction. Validation replicated means antecedent count >=20, confidence >=0.1 and lift >=1.1 on validation; it is an operational measure, not clinical accuracy. Table-wide lift differences are descriptive because consequent distributions differ; use T_target_only vs C for target-matched interpretation.", "",
                  "Holm-adjusted validation p-values are provided under a common U family and common target-only family, so constraints are not awarded a smaller multiplicity denominator. Rules and seeds overlap; the three splits are robustness checks, not three independent cohorts. The pilot does not support causal/clinical claims.", "",
                  f"Parity passed in all {len(parity)} cells and every repeat: U vertical = FP-growth; C postfilter = pushdown = projected FP-growth, including exact antecedent/consequent/joint counts. Target-only = all U rules with RHS stroke=1. Direct row scans also checked sampled rule metrics against src/dsl/metrics.py.", "",
                  "Artifacts: PROTOCOL.json (fixed before mining), raw_timings.csv, timing_summary.csv, quality_summary.csv, split_and_encoding.json, PARITY_CHECKS.json, RUN_STATUS.json and primary rule CSVs.", "",
                  "Replay from project root: `python3.13 experiments/real_data/run_stroke_comparison.py`. Each run creates a fresh attempt directory. This is a new real-data baseline; it does not alter the closed W2.1 result or establish method novelty."])
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
