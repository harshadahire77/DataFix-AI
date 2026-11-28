import pandas as pd


def remove_duplicates(df):
    result = df.copy()

    # Preserve original row indexes
    return result.drop_duplicates(keep="first").copy()


def normalize_text(df, column):
    result = df.copy()

    result[column] = (
        result[column]
        .astype("string")
        .str.strip()
        .str.title()
    )

    return result


def convert_to_numeric(df, column):
    result = df.copy()

    result[column] = pd.to_numeric(
        result[column],
        errors="coerce"
    )

    return result


def invalidate_negative_values(df, column):
    result = df.copy()

    if not pd.api.types.is_numeric_dtype(result[column]):
        raise ValueError(
            f"{column} must be converted to numeric first"
        )

    result[column] = result[column].mask(
        result[column] < 0
    )

    return result


def fill_missing_median(df, column):
    result = df.copy()

    if not pd.api.types.is_numeric_dtype(result[column]):
        raise ValueError(
            f"{column} must be numeric"
        )

    median = result[column].median()

    if pd.isna(median):
        raise ValueError(
            "Cannot calculate median"
        )

    result[column] = result[column].fillna(median)

    return result


def fill_missing_mode(df, column):
    result = df.copy()

    mode = result[column].mode()

    if mode.empty:
        raise ValueError(
            "Cannot calculate mode"
        )

    result[column] = result[column].fillna(
        mode.iloc[0]
    )

    return result


# Registry of available cleaning tools

TOOL_REGISTRY = {
    "remove_duplicates": remove_duplicates,
    "normalize_text": normalize_text,
    "convert_to_numeric": convert_to_numeric,
    "invalidate_negative_values": invalidate_negative_values,
    "fill_missing_median": fill_missing_median,
    "fill_missing_mode": fill_missing_mode
}