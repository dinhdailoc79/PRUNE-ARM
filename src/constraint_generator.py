"""
LLM-based constraint generation from domain knowledge.
Phase 4: Core contribution — RAG → LLM → Formal Constraints.
"""

import json
import os
from typing import Dict, List, Optional, Any

import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()


# === Constraint Schema ===
CONSTRAINT_SCHEMA = {
    "must_have": [],           # Items that MUST appear in rules
    "must_not_have": [],       # Items to EXCLUDE from rules
    "category_constraints": {
        "include": [],         # Categories to focus on
        "exclude": [],         # Categories to exclude
    },
    "min_support_override": None,     # Suggested minimum support
    "min_confidence_override": None,  # Suggested minimum confidence
    "min_lift_override": None,        # Suggested minimum lift
    "max_rule_length": None,          # Maximum items in a rule
    "domain_rules": [],        # Free-text domain-specific rules
    "reasoning": [],           # Explanations for each constraint
}


# === Prompt Template ===
CONSTRAINT_GENERATION_PROMPT = """You are a domain expert analyzing a transactional dataset for association rule mining.

### Domain Knowledge (retrieved from knowledge base):
{retrieved_context}

### Dataset Information:
- Domain: {domain_description}
- Number of transactions: {n_transactions}
- Number of unique items: {n_items}
- Top 20 most frequent items: {top_items}
- Item categories available: {categories}

### Task:
Based on the domain knowledge and dataset information above, generate mining constraints that will help focus the association rule mining process on discovering meaningful, business-relevant patterns.

Generate constraints in the following JSON format:
```json
{{
    "must_have": ["item1", "item2"],
    "must_not_have": ["item3"],
    "category_constraints": {{
        "include": ["category1", "category2"],
        "exclude": ["category3"]
    }},
    "min_support_override": 0.02,
    "min_confidence_override": 0.5,
    "min_lift_override": 1.5,
    "max_rule_length": 4,
    "domain_rules": [
        "Description of domain-specific constraint 1",
        "Description of domain-specific constraint 2"
    ],
    "reasoning": [
        "Explanation for must_have choices",
        "Explanation for must_not_have choices",
        "Explanation for category constraints",
        "Explanation for threshold adjustments"
    ]
}}
```

### Important Guidelines:
1. Only include items that actually exist in the dataset (refer to the top items list)
2. Constraints should be based on the retrieved domain knowledge, not made up
3. Provide clear reasoning for each constraint
4. Focus on business-meaningful patterns, not statistical artifacts
5. Be conservative — it's better to have fewer high-quality constraints than many weak ones

Generate the JSON constraints:"""


def setup_gemini(api_key: Optional[str] = None) -> genai.GenerativeModel:
    """Initialize Gemini API."""
    key = api_key or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise ValueError("GOOGLE_API_KEY not found. Set it in .env file.")
    
    genai.configure(api_key=key)
    model = genai.GenerativeModel('gemini-2.0-flash')
    return model


def generate_constraints(
    model: genai.GenerativeModel,
    retrieved_context: List[str],
    dataset_info: Dict[str, Any],
) -> Dict:
    """
    Generate mining constraints using LLM + retrieved domain knowledge.
    
    Args:
        model: Gemini model instance
        retrieved_context: List of relevant document chunks from RAG
        dataset_info: Dictionary with dataset metadata
            - domain_description: str
            - n_transactions: int
            - n_items: int
            - top_items: list of (item, frequency) tuples
            - categories: list of category names
    
    Returns:
        Dictionary of parsed constraints
    """
    # Format the prompt
    context_text = "\n\n---\n\n".join(retrieved_context)
    top_items_text = ", ".join(
        [f"{item} ({freq})" for item, freq in dataset_info.get('top_items', [])]
    )
    categories_text = ", ".join(dataset_info.get('categories', ['N/A']))
    
    prompt = CONSTRAINT_GENERATION_PROMPT.format(
        retrieved_context=context_text,
        domain_description=dataset_info.get('domain_description', 'Retail/Grocery'),
        n_transactions=dataset_info.get('n_transactions', 'Unknown'),
        n_items=dataset_info.get('n_items', 'Unknown'),
        top_items=top_items_text,
        categories=categories_text,
    )
    
    # Call LLM
    response = model.generate_content(prompt)
    raw_text = response.text
    
    # Parse JSON from response
    constraints = parse_constraint_json(raw_text)
    
    return constraints


def parse_constraint_json(raw_text: str) -> Dict:
    """
    Extract and parse JSON constraints from LLM response.
    Handles cases where JSON is wrapped in markdown code blocks.
    """
    # Try to find JSON block in response
    text = raw_text.strip()
    
    # Remove markdown code block markers
    if "```json" in text:
        start = text.index("```json") + 7
        end = text.index("```", start)
        text = text[start:end].strip()
    elif "```" in text:
        start = text.index("```") + 3
        end = text.index("```", start)
        text = text[start:end].strip()
    
    try:
        constraints = json.loads(text)
    except json.JSONDecodeError:
        # Fallback: try to find any JSON object in the text
        import re
        json_match = re.search(r'\{[\s\S]*\}', text)
        if json_match:
            try:
                constraints = json.loads(json_match.group())
            except json.JSONDecodeError:
                print(f"WARNING: Could not parse LLM response as JSON.")
                print(f"Raw response:\n{raw_text[:500]}")
                constraints = CONSTRAINT_SCHEMA.copy()
        else:
            print(f"WARNING: No JSON found in LLM response.")
            constraints = CONSTRAINT_SCHEMA.copy()
    
    # Validate and fill missing fields
    validated = CONSTRAINT_SCHEMA.copy()
    for key in CONSTRAINT_SCHEMA:
        if key in constraints:
            validated[key] = constraints[key]
    
    return validated


def apply_constraints_to_rules(
    rules_df, 
    constraints: Dict,
    item_categories: Optional[Dict[str, str]] = None,
) -> 'pd.DataFrame':
    """
    Apply parsed constraints to filter association rules.
    
    Args:
        rules_df: DataFrame of association rules from mlxtend
        constraints: Parsed constraint dictionary
        item_categories: Optional mapping of item → category
    
    Returns:
        Filtered DataFrame of rules
    """
    import pandas as pd
    
    filtered = rules_df.copy()
    applied_log = []
    
    # 1. Must-have constraint
    must_have = constraints.get('must_have', [])
    if must_have:
        mask = pd.Series([False] * len(filtered), index=filtered.index)
        for item in must_have:
            item_lower = item.lower()
            mask |= filtered['antecedents'].apply(
                lambda x: any(item_lower in i.lower() for i in x)
            )
            mask |= filtered['consequents'].apply(
                lambda x: any(item_lower in i.lower() for i in x)
            )
        before = len(filtered)
        filtered = filtered[mask]
        applied_log.append(f"must_have {must_have}: {before} → {len(filtered)} rules")
    
    # 2. Must-not-have constraint
    must_not_have = constraints.get('must_not_have', [])
    if must_not_have:
        mask = pd.Series([True] * len(filtered), index=filtered.index)
        for item in must_not_have:
            item_lower = item.lower()
            mask &= ~filtered['antecedents'].apply(
                lambda x: any(item_lower in i.lower() for i in x)
            )
            mask &= ~filtered['consequents'].apply(
                lambda x: any(item_lower in i.lower() for i in x)
            )
        before = len(filtered)
        filtered = filtered[mask]
        applied_log.append(f"must_not_have {must_not_have}: {before} → {len(filtered)} rules")
    
    # 3. Category constraints (if item_categories mapping provided)
    cat_constraints = constraints.get('category_constraints', {})
    if item_categories and cat_constraints:
        include_cats = [c.lower() for c in cat_constraints.get('include', [])]
        exclude_cats = [c.lower() for c in cat_constraints.get('exclude', [])]
        
        def items_in_categories(itemset, categories):
            return any(
                item_categories.get(item, '').lower() in categories
                for item in itemset
            )
        
        if include_cats:
            before = len(filtered)
            mask = (
                filtered['antecedents'].apply(lambda x: items_in_categories(x, include_cats)) |
                filtered['consequents'].apply(lambda x: items_in_categories(x, include_cats))
            )
            filtered = filtered[mask]
            applied_log.append(f"include_categories {include_cats}: {before} → {len(filtered)} rules")
        
        if exclude_cats:
            before = len(filtered)
            mask = ~(
                filtered['antecedents'].apply(lambda x: items_in_categories(x, exclude_cats)) &
                filtered['consequents'].apply(lambda x: items_in_categories(x, exclude_cats))
            )
            filtered = filtered[mask]
            applied_log.append(f"exclude_categories {exclude_cats}: {before} → {len(filtered)} rules")
    
    # 4. Threshold overrides
    min_support = constraints.get('min_support_override')
    if min_support and isinstance(min_support, (int, float)):
        before = len(filtered)
        filtered = filtered[filtered['support'] >= min_support]
        applied_log.append(f"min_support={min_support}: {before} → {len(filtered)} rules")
    
    min_confidence = constraints.get('min_confidence_override')
    if min_confidence and isinstance(min_confidence, (int, float)):
        before = len(filtered)
        filtered = filtered[filtered['confidence'] >= min_confidence]
        applied_log.append(f"min_confidence={min_confidence}: {before} → {len(filtered)} rules")
    
    min_lift = constraints.get('min_lift_override')
    if min_lift and isinstance(min_lift, (int, float)):
        before = len(filtered)
        filtered = filtered[filtered['lift'] >= min_lift]
        applied_log.append(f"min_lift={min_lift}: {before} → {len(filtered)} rules")
    
    # 5. Max rule length
    max_length = constraints.get('max_rule_length')
    if max_length and isinstance(max_length, int):
        before = len(filtered)
        filtered = filtered[
            (filtered['antecedents'].apply(len) + filtered['consequents'].apply(len)) <= max_length
        ]
        applied_log.append(f"max_rule_length={max_length}: {before} → {len(filtered)} rules")
    
    # Log applied constraints
    print("=== Constraints Applied ===")
    for log in applied_log:
        print(f"  {log}")
    print(f"  Final: {len(rules_df)} → {len(filtered)} rules "
          f"(reduction: {(1 - len(filtered)/max(len(rules_df),1))*100:.1f}%)")
    
    return filtered


def get_dataset_metadata(df_encoded, transaction_list=None) -> Dict:
    """Extract dataset metadata for the prompt."""
    import pandas as pd
    
    # Item frequencies
    item_freq = df_encoded.sum().sort_values(ascending=False)
    top_items = [(item, int(freq)) for item, freq in item_freq.head(20).items()]
    
    return {
        'n_transactions': len(df_encoded),
        'n_items': len(df_encoded.columns),
        'top_items': top_items,
        'all_items': list(df_encoded.columns),
    }


# === RAG Query Templates ===
RAG_QUERIES = [
    "What products are commonly purchased together in grocery stores?",
    "What product categories should be excluded from market basket analysis?",
    "What are the business rules for product bundling and cross-selling in retail?",
    "What food items have known complementary relationships?",
    "What are common promotional strategies for grocery product combinations?",
]


if __name__ == "__main__":
    print("Constraint Generation module loaded successfully.")
    print(f"Number of RAG query templates: {len(RAG_QUERIES)}")
    print(f"Constraint schema keys: {list(CONSTRAINT_SCHEMA.keys())}")
