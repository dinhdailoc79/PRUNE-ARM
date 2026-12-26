"""
Baseline unconstrained mining pipeline.
Phase 2: Mine all association rules without any constraints.
"""

import time
import pandas as pd
from mlxtend.frequent_patterns import fpgrowth, apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder


def load_groceries_dataset(filepath: str) -> pd.DataFrame:
    """Load and preprocess the Groceries dataset from Kaggle."""
    df = pd.read_csv(filepath)
    
    # Group by transaction (Member_number + Date)
    if 'Member_number' in df.columns and 'Date' in df.columns:
        transactions = df.groupby(['Member_number', 'Date'])['itemDescription'].apply(list).reset_index()
        transaction_list = transactions['itemDescription'].tolist()
    elif 'Transaction' in df.columns:
        transactions = df.groupby('Transaction')['Item'].apply(list).reset_index()
        transaction_list = transactions['Item'].tolist()
    else:
        # Try generic format: each row is a transaction, items separated by comma
        transaction_list = []
        for _, row in df.iterrows():
            items = [str(item).strip() for item in row if pd.notna(item) and str(item).strip()]
            if items:
                transaction_list.append(items)
    
    return transaction_list


def encode_transactions(transaction_list: list) -> pd.DataFrame:
    """One-hot encode transaction data for mining algorithms."""
    te = TransactionEncoder()
    te_ary = te.fit_transform(transaction_list)
    df_encoded = pd.DataFrame(te_ary, columns=te.columns_)
    return df_encoded


def mine_unconstrained(
    df_encoded: pd.DataFrame,
    algorithm: str = "fpgrowth",
    min_support: float = 0.01,
    min_confidence: float = 0.1,
    min_lift: float = 1.0
) -> dict:
    """
    Run unconstrained association rule mining.
    
    Returns:
        dict with keys: 'itemsets', 'rules', 'metrics'
    """
    start_time = time.time()
    
    # Step 1: Find frequent itemsets
    if algorithm == "fpgrowth":
        freq_itemsets = fpgrowth(df_encoded, min_support=min_support, use_colnames=True)
    elif algorithm == "apriori":
        freq_itemsets = apriori(df_encoded, min_support=min_support, use_colnames=True)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    
    itemset_time = time.time() - start_time
    
    # Step 2: Generate association rules
    rules = association_rules(freq_itemsets, metric="confidence", min_threshold=min_confidence)
    
    # Step 3: Filter by lift
    rules = rules[rules['lift'] >= min_lift]
    
    total_time = time.time() - start_time
    
    # Step 4: Compute metrics
    metrics = {
        'algorithm': algorithm,
        'min_support': min_support,
        'min_confidence': min_confidence,
        'min_lift': min_lift,
        'n_transactions': len(df_encoded),
        'n_items': len(df_encoded.columns),
        'n_frequent_itemsets': len(freq_itemsets),
        'n_rules': len(rules),
        'avg_support': rules['support'].mean() if len(rules) > 0 else 0,
        'avg_confidence': rules['confidence'].mean() if len(rules) > 0 else 0,
        'avg_lift': rules['lift'].mean() if len(rules) > 0 else 0,
        'median_lift': rules['lift'].median() if len(rules) > 0 else 0,
        'max_lift': rules['lift'].max() if len(rules) > 0 else 0,
        'itemset_mining_time_s': round(itemset_time, 4),
        'total_time_s': round(total_time, 4),
    }
    
    return {
        'itemsets': freq_itemsets,
        'rules': rules,
        'metrics': metrics
    }


def analyze_rule_quality(rules: pd.DataFrame) -> dict:
    """
    Analyze quality of mined rules to identify trivial/redundant patterns.
    """
    if len(rules) == 0:
        return {'total': 0, 'trivial': 0, 'redundant': 0, 'interesting': 0}
    
    # Trivial rules: very high support (common items bought together by chance)
    trivial = rules[rules['lift'] < 1.1]
    
    # Weak rules: low confidence
    weak = rules[rules['confidence'] < 0.3]
    
    # Strong/interesting rules
    interesting = rules[(rules['lift'] >= 1.5) & (rules['confidence'] >= 0.3)]
    
    return {
        'total': len(rules),
        'trivial_count': len(trivial),
        'trivial_pct': round(len(trivial) / len(rules) * 100, 1),
        'weak_count': len(weak),
        'weak_pct': round(len(weak) / len(rules) * 100, 1),
        'interesting_count': len(interesting),
        'interesting_pct': round(len(interesting) / len(rules) * 100, 1),
    }


if __name__ == "__main__":
    # Quick test with sample data
    sample_transactions = [
        ['milk', 'bread', 'butter'],
        ['milk', 'bread'],
        ['milk', 'diapers', 'beer'],
        ['bread', 'butter', 'eggs'],
        ['milk', 'bread', 'butter', 'eggs'],
        ['bread', 'eggs'],
        ['milk', 'bread', 'diapers'],
        ['milk', 'butter'],
        ['bread', 'butter'],
        ['milk', 'bread', 'butter', 'diapers'],
    ]
    
    df_enc = encode_transactions(sample_transactions)
    print(f"Encoded shape: {df_enc.shape}")
    print(f"Items: {list(df_enc.columns)}")
    
    result = mine_unconstrained(df_enc, min_support=0.2, min_confidence=0.3)
    
    print(f"\n=== Baseline Mining Results ===")
    for k, v in result['metrics'].items():
        print(f"  {k}: {v}")
    
    print(f"\n=== Top 10 Rules by Lift ===")
    top_rules = result['rules'].sort_values('lift', ascending=False).head(10)
    for _, rule in top_rules.iterrows():
        ant = ', '.join(list(rule['antecedents']))
        con = ', '.join(list(rule['consequents']))
        print(f"  {ant} => {con}  (sup={rule['support']:.3f}, conf={rule['confidence']:.3f}, lift={rule['lift']:.3f})")
    
    quality = analyze_rule_quality(result['rules'])
    print(f"\n=== Rule Quality Analysis ===")
    for k, v in quality.items():
        print(f"  {k}: {v}")
