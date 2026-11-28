import pandas as pd
import pytest

from agents.repair_agent import repair_agent
from agents.verifier_agent import verifier_agent
from tools.validation_tools import validate_plan


def make_action(tool, column=None):

    return {
        "tool": tool,
        "column": column,
        "reason": "Automated test",
        "priority": "high"
    }


def test_repair_without_approval():

    df = pd.DataFrame({
        "age": [25, -5]
    })

    with pytest.raises(PermissionError):

        repair_agent(
            df,
            {"actions": []},
            {},
            approved=False
        )


def test_unknown_tool():

    df = pd.DataFrame({
        "age": [25, 30]
    })

    plan = {
        "actions": [
            make_action("unknown_tool", "age")
        ]
    }

    with pytest.raises(ValueError):

        validate_plan(df, plan, {})


def test_protected_identifier():

    df = pd.DataFrame({
        "employee_id": [101, 102]
    })

    plan = {
        "actions": [
            make_action(
                "convert_to_numeric",
                "employee_id"
            )
        ]
    }

    rules = {
        "employee_id": {
            "numeric": True
        }
    }

    with pytest.raises(ValueError):

        validate_plan(df, plan, rules)


def test_unauthorized_text_normalization():

    df = pd.DataFrame({
        "city": ["pune", "PUNE"]
    })

    plan = {
        "actions": [
            make_action("normalize_text", "city")
        ]
    }

    with pytest.raises(ValueError):

        validate_plan(df, plan, {})


def test_disabled_imputation():

    df = pd.DataFrame({
        "salary": [45000, None, 60000]
    })

    plan = {
        "actions": [
            make_action(
                "fill_missing_median",
                "salary"
            )
        ]
    }

    with pytest.raises(ValueError):

        validate_plan(df, plan, {})


def test_repeated_operation():

    df = pd.DataFrame({
        "city": ["pune", "PUNE"]
    })

    rules = {
        "city": {
            "normalize_text": True
        }
    }

    plan = {
        "actions": [
            make_action("normalize_text", "city"),
            make_action("normalize_text", "city")
        ]
    }

    with pytest.raises(ValueError):

        validate_plan(df, plan, rules)


def test_invalid_operation_order():

    df = pd.DataFrame({
        "age": ["25", "-5", "unknown"]
    })

    rules = {
        "age": {
            "numeric": True,
            "non_negative": True
        }
    }

    plan = {
        "actions": [
            make_action(
                "invalidate_negative_values",
                "age"
            ),
            make_action(
                "convert_to_numeric",
                "age"
            )
        ]
    }

    with pytest.raises(ValueError):

        validate_plan(df, plan, rules)


def test_duplicate_indexes_preserved():

    df = pd.DataFrame({
        "id": [1, 2, 1, 3],
        "name": ["Rahul", "Priya", "Rahul", "Amit"]
    })

    plan = {
        "actions": [
            make_action("remove_duplicates")
        ]
    }

    cleaned, history = repair_agent(
        df,
        plan,
        {},
        approved=True
    )

    assert cleaned.index.tolist() == [0, 1, 3]

    assert len(df) == 4
    assert len(cleaned) == 3


def test_original_dataset_unchanged():

    df = pd.DataFrame({
        "age": ["25", "-5", "unknown"]
    })

    original = df.copy(deep=True)

    rules = {
        "age": {
            "numeric": True,
            "non_negative": True
        }
    }

    plan = {
        "actions": [
            make_action("convert_to_numeric", "age"),
            make_action(
                "invalidate_negative_values",
                "age"
            )
        ]
    }

    cleaned, history = repair_agent(
        df,
        plan,
        rules,
        approved=True
    )

    pd.testing.assert_frame_equal(
        df,
        original
    )

    assert cleaned["age"].isna().sum() == 2


def test_verification_success():

    df = pd.DataFrame({
        "city": ["pune", "MUMBAI"]
    })

    rules = {
        "city": {
            "normalize_text": True
        }
    }

    plan = {
        "actions": [
            make_action("normalize_text", "city")
        ]
    }

    cleaned, history = repair_agent(
        df,
        plan,
        rules,
        approved=True
    )

    result = verifier_agent(
        df,
        cleaned,
        rules,
        plan
    )

    assert result["passed"] is True


def test_unauthorized_value_change():

    df = pd.DataFrame({
        "id": [1, 2],
        "salary": [45000, 50000]
    })

    cleaned = df.copy()

    cleaned.loc[0, "salary"] = 999999

    result = verifier_agent(
        df,
        cleaned,
        {},
        {"actions": []}
    )

    assert result["passed"] is False


def test_unauthorized_row_deletion():

    df = pd.DataFrame({
        "id": [1, 2, 3]
    })

    cleaned = df.iloc[:2].copy()

    result = verifier_agent(
        df,
        cleaned,
        {},
        {"actions": []}
    )

    assert result["passed"] is False