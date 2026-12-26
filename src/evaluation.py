"""
Evaluation metrics for comparing mining approaches.
Phase 5: Measure constraint quality and mining performance.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Set, Tuple, Optional


def compute_reduction_rate(n_baseline: int, n_constrained: int) -> float:
    """Compute the percentage of rules removed by constraints."""
    if n_baseline == 0:
        return 0.0
    return round((1 - n_constrained / n_baseline) * 100, 2)


def compute_constraint_precision(
    rag_constraints: Dict,
    expert_constraints: Dict,
) -> Dict[str, float]:
    """
    Compare RAG-generated constraints against expert-defined constraints.
    
    Returns precision and recall for each constraint type.
    """
    results = {}
    
    for key in ['must_have', 'must_not_have']:
        rag_set = set(c.lower() for c in rag_constraints.get(key, []))
        expert_set = set(c.lower() for c in expert_constraints.get(key, []))
        
        if rag_set:
            precision = len(rag_set & expert_set) / len(rag_set)
        else:
            precision = 0.0
        
        if expert_set:
            recall = len(rag_set & expert_set) / len(expert_set)
        else:
            recall = 1.0 if not rag_set else 0.0
        
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        results[key] = {
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'f1': round(f1, 4),
            'rag_count': len(rag_set),
            'expert_count': len(expert_set),
            'overlap': len(rag_set & expert_set),
        }
    
    # Category constraints
    for sub_key in ['include', 'exclude']:
        rag_cats = set(
            c.lower() for c in rag_constraints.get('category_constraints', {}).get(sub_key, [])
        )
        expert_cats = set(
            c.lower() for c in expert_constraints.get('category_constraints', {}).get(sub_key, [])
        )
        
        if rag_cats:
            precision = len(rag_cats & expert_cats) / len(rag_cats)
        else:
            precision = 0.0
        
        if expert_cats:
            recall = len(rag_cats & expert_cats) / len(expert_cats)
        else:
            recall = 1.0 if not rag_cats else 0.0
        
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        results[f'category_{sub_key}'] = {
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'f1': round(f1, 4),
        }
    
    return results


def compute_pattern_quality(rules: pd.DataFrame) -> Dict[str, float]:
    """Compute pattern quality metrics for a set of rules."""
    if len(rules) == 0:
        return {
            'n_rules': 0,
            'avg_support': 0, 'avg_confidence': 0, 'avg_lift': 0,
            'median_lift': 0, 'max_lift': 0, 'std_lift': 0,
        }
    
    return {
        'n_rules': len(rules),
        'avg_support': round(rules['support'].mean(), 4),
        'avg_confidence': round(rules['confidence'].mean(), 4),
        'avg_lift': round(rules['lift'].mean(), 4),
        'median_lift': round(rules['lift'].median(), 4),
        'max_lift': round(rules['lift'].max(), 4),
        'std_lift': round(rules['lift'].std(), 4),
        'pct_high_lift': round((rules['lift'] >= 2.0).sum() / len(rules) * 100, 2),
        'pct_high_confidence': round((rules['confidence'] >= 0.5).sum() / len(rules) * 100, 2),
    }


def compute_coverage(
    constrained_rules: pd.DataFrame,
    expert_interesting_rules: pd.DataFrame,
) -> float:
    """
    Compute what percentage of expert-judged interesting rules
    are retained by the constrained approach.
    """
    if len(expert_interesting_rules) == 0:
        return 100.0
    
    # Convert rule sets to comparable format
    def rule_key(row):
        ant = frozenset(row['antecedents'])
        con = frozenset(row['consequents'])
        return (ant, con)
    
    expert_keys = set(
        rule_key(row) for _, row in expert_interesting_rules.iterrows()
    )
    constrained_keys = set(
        rule_key(row) for _, row in constrained_rules.iterrows()
    )
    
    retained = expert_keys & constrained_keys
    coverage = len(retained) / len(expert_keys) * 100
    
    return round(coverage, 2)


def compute_hallucination_rate(
    constraints: Dict,
    valid_items: List[str],
    valid_categories: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Compute the rate of hallucinated (invalid) constraints.
    A constraint is hallucinated if it references items/categories
    that don't exist in the dataset.
    """
    valid_items_lower = set(i.lower() for i in valid_items)
    
    total_constraints = 0
    hallucinated = 0
    details = []
    
    # Check must_have items
    for item in constraints.get('must_have', []):
        total_constraints += 1
        if item.lower() not in valid_items_lower:
            hallucinated += 1
            details.append(f"must_have '{item}' not in dataset")
    
    # Check must_not_have items
    for item in constraints.get('must_not_have', []):
        total_constraints += 1
        if item.lower() not in valid_items_lower:
            hallucinated += 1
            details.append(f"must_not_have '{item}' not in dataset")
    
    # Check category constraints
    if valid_categories:
        valid_cats_lower = set(c.lower() for c in valid_categories)
        for sub_key in ['include', 'exclude']:
            for cat in constraints.get('category_constraints', {}).get(sub_key, []):
                total_constraints += 1
                if cat.lower() not in valid_cats_lower:
                    hallucinated += 1
                    details.append(f"category_{sub_key} '{cat}' not in dataset")
    
    rate = hallucinated / total_constraints if total_constraints > 0 else 0.0
    
    return {
        'total_constraints': total_constraints,
        'hallucinated': hallucinated,
        'hallucination_rate': round(rate, 4),
        'details': details,
    }


def create_comparison_table(
    results: Dict[str, Dict],
) -> pd.DataFrame:
    """
    Create a comparison table across multiple mining approaches.
    
    Args:
        results: Dict mapping approach name to its metrics dict
                 e.g., {'Unconstrained': {...}, 'Manual': {...}, 'RAG-Auto': {...}}
    """
    rows = []
    for approach, metrics in results.items():
        row = {'Approach': approach}
        row.update(metrics)
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df.set_index('Approach', inplace=True)
    
    return df


if __name__ == "__main__":
    # Quick test
    print("Evaluation module loaded successfully.")
    
    # Test reduction rate
    rate = compute_reduction_rate(5000, 900)
    print(f"Reduction rate: {rate}%")
    
    # Test constraint precision
    rag = {'must_have': ['milk', 'bread', 'cheese'], 'must_not_have': ['soap']}
    expert = {'must_have': ['milk', 'bread', 'eggs'], 'must_not_have': ['soap', 'detergent']}
    
    results = compute_constraint_precision(rag, expert)
    print(f"Constraint Precision/Recall: {results}")
