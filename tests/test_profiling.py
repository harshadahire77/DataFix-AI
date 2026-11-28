import pandas as pd

from tools.profiling_tools import (
    detect_missing_values,
    detect_duplicates,
    detect_invalid_numeric_values,
    detect_negative_values,
    detect_inconsistent_text,
    detect_outliers,
    detect_text_format_changes,
    profile_dataset
)


def test_missing_values():

    df = pd.DataFrame({
        "age": [25, None, 30],
        "salary": [45000, 50000, None]
    })

    assert detect_missing_values(df) == {
        "age": 1,
        "salary": 1
    }


def test_duplicates():

    df = pd.DataFrame({
        "id": [1, 2, 1],
        "name": ["Rahul", "Priya", "Rahul"]
    })

    assert detect_duplicates(df) == 1


def test_invalid_numeric_values():

    df = pd.DataFrame({
        "age": ["25", "unknown", "30"]
    })

    assert detect_invalid_numeric_values(
        df, "age"
    ) == 1


def test_negative_values():

    df = pd.DataFrame({
        "age": [25, -5, 30, -2]
    })

    assert detect_negative_values(
        df, "age"
    ) == 2


def test_inconsistent_text():

    df = pd.DataFrame({
        "city": ["Pune", "pune", "PUNE"]
    })

    result = detect_inconsistent_text(
        df, "city"
    )

    assert "pune" in result

    assert len(result["pune"]) == 3


def test_outlier_detection():

    df = pd.DataFrame({
        "salary": [
            40000, 45000, 50000,
            55000, 60000, 99999999
        ]
    })

    assert detect_outliers(
        df, "salary"
    ) == 1


def test_text_format_changes():

    df = pd.DataFrame({
        "city": ["pune", "MUMBAI", "Delhi"]
    })

    assert detect_text_format_changes(
        df, "city"
    ) == 2


def test_complete_profile():

    df = pd.DataFrame({
        "age": ["25", "-5", "unknown"],
        "city": ["Pune", "pune", "Delhi"]
    })

    rules = {
        "age": {
            "numeric": True,
            "non_negative": True
        },
        "city": {
            "normalize_text": True
        }
    }

    report = profile_dataset(df, rules)

    assert report["total_rows"] == 3
    assert report["total_columns"] == 2

    assert report[
        "invalid_numeric_values"
    ]["age"] == 1

    assert report[
        "negative_values"
    ]["age"] == 1