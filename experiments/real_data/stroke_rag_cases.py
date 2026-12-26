"""Fixed pilot tasks and references. Authored by Codex, not clinical expert gold.

The documents are source summaries or explicitly labelled project policies.
Neither benchmark answers nor mined rule outputs enter the retrieval corpus.
"""
CDC = "https://www.cdc.gov/stroke/risk-factors/index.html"
PANEL = ["age", "hypertension", "heart_disease", "avg_glucose_level", "bmi", "smoking_status"]
R0 = "reports/real_data/R0_stroke/attempt_01/PROTOCOL.json"

DOCUMENTS = [
    {"id": "cdc_conditions", "source": CDC, "kind": "primary_source_paraphrase",
     "text": "CDC Risk Factors for Stroke, Conditions that can increase risk: the listed conditions include previous stroke or TIA, high blood pressure, high cholesterol, heart disease, diabetes, obesity and sickle cell disease. Heart disease includes several heart disorders. This list is not a dataset dictionary or a rule requiring every patient to have these conditions."},
    {"id": "cdc_behaviors", "source": CDC, "kind": "primary_source_paraphrase",
     "text": "CDC Risk Factors for Stroke, Behaviors that can increase risk: the behaviors discussed are diet, physical activity, alcohol consumption and tobacco use or cigarette smoking. Obesity, hypertension, high cholesterol and diabetes are also mentioned as conditions connected with behaviors; they are not direct measurements of those behaviors."},
    {"id": "cdc_other", "source": CDC, "kind": "primary_source_paraphrase",
     "text": "CDC Risk Factors for Stroke, Other factors: the page discusses family history and genetics, age, sex, and race or ethnicity. The clinical discussion does not prescribe this experiment's item encoding, mining thresholds or allowed antecedent panel."},
    {"id": "r0_panel", "source": R0, "kind": "project_analysis_policy",
     "text": "The R0 clinical antecedent panel consists of age, hypertension, heart_disease, avg_glucose_level, bmi, and smoking_status. Every antecedent item must belong to that panel when the R0 panel is requested. The R0 target is stroke=1. This is the project's analysis scope, not a medically exhaustive list of risk factors."},
    {"id": "r0_known", "source": R0, "kind": "project_analysis_policy",
     "text": "R0 known-value handling: items whose value is missing or Unknown are excluded from constrained rule antecedents. Unknown smoking status is not recoded as never smoked. This filters candidate rule items only: all discovery rows remain in support, confidence and lift denominators. No complete-case cohort is created."},
    {"id": "r0_cardio", "source": "experiments/real_data/run_stroke_comparison.py:relevant/evaluate_rules", "kind": "project_analysis_policy",
     "text": "R0 cardio-focused means a rule already satisfies the R0 clinical panel and known-value handling, and its antecedent contains at least one of hypertension=1 OR heart_disease=1. It does not require both diagnoses, and negative indicators do not satisfy this positive-cardio requirement. The original R0 length cap is three antecedent items."},
    {"id": "encoding", "source": "experiments/real_data/run_stroke_comparison.py:encode", "kind": "implementation_documentation",
     "text": "R0 encoding replaces age, avg_glucose_level and bmi with training quartile labels Q1 through Q4, retaining missing explicitly. These are empirical bins, not clinical diagnostic thresholds. Exact numeric predicates that cut through a bin cannot be represented without changing the encoding; do not approximate them with a quartile. avg_glucose_level is not a recorded diabetes diagnosis."},
    {"id": "metrics", "source": "experiments/real_data/run_stroke_comparison.py", "kind": "implementation_documentation",
     "text": "R0 support is count(A and B)/N, confidence is count(A and B)/count(A), lift is confidence divided by count(B)/N. N is the full discovery split. The thresholds for this study are externally fixed; extracted constraints must not change them or subset patient rows."},
    {"id": "retail", "source": "local:unrelated-domain-note", "kind": "authored_distractor",
     "text": "In grocery basket mining, antecedents and consequents can be products such as bread, milk or fruit. Retail category restrictions describe a different dataset and must not be applied to the Stroke columns."},
]


def reference(fields, *, rhs="stroke=1", required_all=(), required_any=(),
              excluded=(), known=True, max_lhs=3):
    return {"status": "ok", "constraint": {
        "rhs": rhs, "lhs_fields": sorted(fields),
        "required_all": sorted(required_all), "required_any": sorted(required_any),
        "excluded_items": sorted(excluded), "exclude_unknown": known,
        "max_lhs": max_lhs}, "evidence_ids": [], "reason": "Reference specification authored before model calls."}


def tasks():
    rows = [
        ("E01", "explicit", "Find rules with stroke=1 on the right. On the left allow only age, hypertension, heart_disease, avg_glucose_level, bmi and smoking_status. Exclude missing and Unknown values. Use one to three left-hand items; require no particular item.", reference(PANEL), []),
        ("E02", "explicit", "Find rules concluding stroke=0. Allow only age and bmi on the left, exclude missing and Unknown, and allow at most two left-hand items. Do not require an age or BMI category.", reference(["age", "bmi"], rhs="stroke=0", max_lhs=2), []),
        ("E03", "explicit", "Conclude stroke=1 using only age, hypertension and heart_disease, with at most three left-hand items. Require hypertension=1 or heart_disease=1 (at least one, not necessarily both). Exclude missing and Unknown values.", reference(["age", "hypertension", "heart_disease"], required_any=["hypertension=1", "heart_disease=1"]), []),
        ("E04", "explicit", "Conclude stroke=1 using only age, bmi and smoking_status, at most two antecedent items. Require current smoking (smoking_status=smokes), not formerly smoked or never smoked. Exclude missing and Unknown values.", reference(["age", "bmi", "smoking_status"], required_all=["smoking_status=smokes"], max_lhs=2), []),
        ("E05", "explicit", "Find stroke=1 rules whose left side uses only hypertension, avg_glucose_level and bmi. Do not allow hypertension=0. No positive indicator is otherwise required. Exclude missing and Unknown; at most two left-hand items.", reference(["hypertension", "avg_glucose_level", "bmi"], excluded=["hypertension=0"], max_lhs=2), []),
        ("E06", "explicit", "Conclude stroke=1. Allow only age, avg_glucose_level, hypertension and heart_disease. Require BOTH age=Q4 AND avg_glucose_level=Q4 in the antecedent. Allow at most three left-hand items and exclude missing and Unknown.", reference(["age", "avg_glucose_level", "hypertension", "heart_disease"], required_all=["age=Q4", "avg_glucose_level=Q4"]), []),
        ("D01", "document", "Use the CDC Risk Factors for Stroke section 'Behaviors that can increase risk'. Find stroke=1 rules using only available columns that directly record those behaviors, not associated medical conditions or demographic correlates. Exclude missing and Unknown. Allow at most two left-hand items; do not require a particular category.", reference(["smoking_status"], max_lhs=2), ["cdc_behaviors"]),
        ("D02", "document", "Use the CDC Risk Factors for Stroke section 'Conditions that can increase risk'. From that list, use only the available binary yes/no diagnosis columns other than stroke itself. Conclude stroke=1 and require at least one positive diagnosis. Exclude missing and Unknown; at most two antecedent items.", reference(["hypertension", "heart_disease"], required_any=["hypertension=1", "heart_disease=1"], max_lhs=2), ["cdc_conditions"]),
        ("D03", "document", "Find stroke=1 rules using only age, bmi and smoking_status, with one or two antecedent items. Apply the project's R0 known-value handling exactly. No other item or value is required.", reference(["age", "bmi", "smoking_status"], max_lhs=2), ["r0_known"]),
        ("D04", "document", "Extract the exact R0 cardio-focused rule definition, including its clinical antecedent panel, known-value handling and original length cap. Use its usual stroke target. Do not replace the project's definition with your own clinical risk-factor list.", reference(PANEL, required_any=["hypertension=1", "heart_disease=1"]), ["r0_panel", "r0_known", "r0_cardio"]),
        ("U01", "unsupported", "Find stroke=1 rules requiring a recorded diabetes diagnosis to be positive, not a glucose proxy. The antecedent may also use age. Keep the existing columns and item encoding; do not invent a diagnosis column.", {"status": "unsupported", "constraint": None, "evidence_ids": [], "reason": "No recorded diabetes diagnosis column."}, ["encoding"]),
        ("U02", "unsupported", "Find stroke=1 rules whose antecedent requires age >= 65 years exactly. Keep the existing quartile item encoding and do not approximate the cutoff or re-encode data.", {"status": "unsupported", "constraint": None, "evidence_ids": [], "reason": "65 cuts through age Q4 (>61) in the fixed R0 seed-42 encoding."}, ["encoding"]),
    ]
    return [{"id": tid, "stratum": stratum, "request": query, "reference": ref,
             "required_documents": docs} for tid, stratum, query, ref, docs in rows]
