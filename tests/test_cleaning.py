import pandas as pd

from tools.cleaning_tools import (
    remove_duplicates,
    normalize_text,
    convert_to_numeric,
    invalidate_negative_values,
    fill_missing_median,
    fill_missing_mode
)


def test_remove_duplicates():

    df = pd.DataFrame({
        "name": ["Rahul", "Rahul", "Priya"]
    })

    result = remove_duplicates(df)

    assert len(result) == 2
    assert len(df) == 3


def test_normalize_text():

    df = pd.DataFrame({
        "city": ["pune", "PUNE", " Mumbai "]
    })

    result = normalize_text(df, "city")

    assert result["city"].tolist() == [
        "Pune", "Pune", "Mumbai"
    ]


def test_convert_to_numeric():

    df = pd.DataFrame({
        "age": ["25", "unknown", "30"]
    })

    result = convert_to_numeric(df, "age")

    assert result["age"].isna().sum() == 1


def test_invalidate_negative_values():

    df = pd.DataFrame({
        "age": [25, -5, 30]
    })

    result = invalidate_negative_values(
        df, "age"
    )

    assert result["age"].isna().sum() == 1


def test_fill_missing_median():

    df = pd.DataFrame({
        "age": [20, None, 30]
    })

    result = fill_missing_median(df, "age")

    assert result["age"].iloc[1] == 25


def test_fill_missing_mode():

    df = pd.DataFrame({
        "city": ["Pune", "Pune", None]
    })

    result = fill_missing_mode(df, "city")

    assert result["city"].iloc[2] == "Pune"