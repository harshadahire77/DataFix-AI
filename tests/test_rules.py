import pandas as pd
import pytest

from tools.rule_tools import (
    detect_columns,
    build_rules
)

from tools.profiling_tools import profile_dataset
from tools.validation_tools import validate_plan


def test_numeric_detection():

    df = pd.DataFrame({
        "age": ["25", "30", "35", "40", "unknown"]
    })

    result = detect_columns(df)

    assert "age" in result["numeric_columns"]


def test_text_detection():

    df = pd.DataFrame({
        "city": ["Pune", "Mumbai", "Delhi"]
    })

    result = detect_columns(df)

    assert "city" in result["text_columns"]


def test_protected_columns():

    df = pd.DataFrame({
        "employee_id": [101, 102, 103],
        "email": ["a@test.com"] * 3
    })

    result = detect_columns(df)

    assert "employee_id" in result["protected_columns"]

    assert "email" in result["protected_columns"]


def test_leading_zero_protection():

    df = pd.DataFrame({
        "reference": ["00123", "00124"]
    })

    result = detect_columns(df)

    assert "reference" in result["protected_columns"]


def test_build_rules():

    rules = build_rules(
        numeric_columns=["age", "salary"],
        non_negative_columns=["age"],
        text_columns=["city"]
    )

    assert rules["age"]["numeric"] is True

    assert rules["age"]["non_negative"] is True

    assert rules["salary"]["non_negative"] is False

    assert rules["city"]["normalize_text"] is True


def test_invalid_non_negative_rule():

    with pytest.raises(ValueError):

        build_rules(
            numeric_columns=["age"],
            non_negative_columns=["city"],
            text_columns=[]
        )


def test_protected_rule():

    with pytest.raises(ValueError):

        build_rules(
            numeric_columns=["employee_id"],
            non_negative_columns=[],
            text_columns=[]
        )


def test_text_format_detection():

    df = pd.DataFrame({
        "city": ["pune", "mumbai", "delhi"]
    })

    rules = {
        "city": {
            "normalize_text": True
        }
    }

    report = profile_dataset(df, rules)

    assert report["text_format_changes"]["city"] == 3


def test_numeric_type_mismatch():

    df = pd.DataFrame({
        "age": ["25", "30", "35"]
    })

    rules = {
        "age": {
            "numeric": True
        }
    }

    report = profile_dataset(df, rules)

    assert report["numeric_type_mismatch"]["age"] is True


def test_protected_value_validation():

    df = pd.DataFrame({
        "reference": ["00123", "00124"]
    })

    rules = {
        "reference": {
            "numeric": True
        }
    }

    plan = {
        "actions": [
            {
                "tool": "convert_to_numeric",
                "column": "reference"
            }
        ]
    }

    with pytest.raises(ValueError):

        validate_plan(df, plan, rules)