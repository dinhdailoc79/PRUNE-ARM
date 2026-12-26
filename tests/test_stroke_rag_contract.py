"""Boundary checks for the R1 task DSL; these do not generate patient data."""
import copy
import json
from pathlib import Path
import sys

import pytest
import jsonschema

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/real_data"))
from run_stroke_rag_comparison import accepts, output_schema, validate, previous_response
from stroke_rag_cases import reference


def test_positive_cardio_is_or_and_only_on_antecedent():
    c = reference(["age", "hypertension", "heart_disease"],
                  required_any=["hypertension=1", "heart_disease=1"])["constraint"]
    assert accepts(("age=Q4", "hypertension=1"), "stroke=1", c)
    assert accepts(("heart_disease=1",), "stroke=1", c)
    assert not accepts(("age=Q4", "hypertension=0"), "stroke=1", c)
    assert not accepts(("hypertension=1",), "stroke=0", c)


def test_require_both_is_not_or():
    c = reference(["age", "avg_glucose_level"],
                  required_all=["age=Q4", "avg_glucose_level=Q4"])["constraint"]
    assert accepts(("age=Q4", "avg_glucose_level=Q4"), "stroke=1", c)
    assert not accepts(("age=Q4",), "stroke=1", c)


def test_unknown_is_not_never_and_field_allowlist_not_requirement():
    c = reference(["age", "smoking_status"])["constraint"]
    assert accepts(("smoking_status=never smoked",), "stroke=1", c)
    assert not accepts(("smoking_status=Unknown",), "stroke=1", c)
    assert not accepts(("bmi=Q4",), "stroke=1", c)


def test_resume_distinguishes_uncalled_jobs_from_saved_answers(tmp_path):
    (tmp_path / "responses").mkdir()
    (tmp_path / "transport_attempts").mkdir()
    saved = {"http_status": 200, "text": "an unchanged model answer"}
    (tmp_path / "responses" / "received.json").write_text(json.dumps(saved), encoding="utf-8")
    (tmp_path / "transport_attempts" / "try0_received.json").write_text(json.dumps(saved), encoding="utf-8")
    assert previous_response(tmp_path, "received.json") == saved
    assert previous_response(tmp_path, "not_called.json") is None
    assert previous_response(None, "not_called.json") is None


def test_resume_rejects_http_200_claim_without_matching_transport_record(tmp_path):
    (tmp_path / "responses").mkdir()
    (tmp_path / "responses" / "export.json").write_text(json.dumps({"http_status": 200, "text": "external export"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unverified API response origin"):
        previous_response(tmp_path, "export.json")


@pytest.mark.parametrize("mutation", ["bool_length", "invented_item", "outcome_on_left", "unsupported_nonnull"])
def test_invalid_constraints_fail_closed(mutation):
    response = reference(["age"])
    schema = output_schema(["age"])
    vocabulary = ["age=Q4", "stroke=1"]
    response = copy.deepcopy(response)
    if mutation == "bool_length":
        response["constraint"]["max_lhs"] = True
    elif mutation == "invented_item":
        response["constraint"]["required_all"] = ["diabetes=1"]
    elif mutation == "outcome_on_left":
        response["constraint"]["required_all"] = ["stroke=1"]
    else:
        response["status"] = "unsupported"
    with pytest.raises((ValueError, jsonschema.ValidationError)):
        validate(response, schema, vocabulary)
