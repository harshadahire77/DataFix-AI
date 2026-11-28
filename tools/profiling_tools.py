import pandas as pd


def load_dataset(file_path):

    return pd.read_csv(file_path)


def detect_missing_values(df):

    return {
        column: int(count)
        for column, count in df.isna().sum().items()
        if count > 0
    }


def detect_duplicates(df):

    return int(df.duplicated().sum())


def detect_data_types(df):

    return {
        column: str(dtype)
        for column, dtype in df.dtypes.items()
    }


def detect_invalid_numeric_values(df, column):

    numeric = pd.to_numeric(
        df[column],
        errors="coerce"
    )

    invalid = (
        df[column].notna()
        & numeric.isna()
    )

    return int(invalid.sum())


def detect_negative_values(df, column):

    numeric = pd.to_numeric(
        df[column],
        errors="coerce"
    )

    return int((numeric < 0).sum())


def detect_inconsistent_text(df, column):

    groups = {}

    values = df[column].dropna().astype(str).unique()

    for value in values:

        key = value.strip().casefold()

        groups.setdefault(key, []).append(value)

    return {
        key: values
        for key, values in groups.items()
        if len(values) > 1
    }


def detect_text_format_changes(df, column):

    values = df[column].astype("string")

    normalized = values.str.strip().str.title()

    changed = (
        values.notna()
        & values.ne(normalized).fillna(False)
    )

    return int(changed.sum())


def detect_outliers(df, column):

    numeric = pd.to_numeric(
        df[column],
        errors="coerce"
    ).dropna()

    if len(numeric) < 4:

        return 0

    q1 = numeric.quantile(0.25)
    q3 = numeric.quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    return int(
        ((numeric < lower) | (numeric > upper)).sum()
    )


def profile_dataset(df, rules=None):

    rules = rules or {}

    report = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "column_names": df.columns.tolist(),
        "missing_values": detect_missing_values(df),
        "duplicate_rows": detect_duplicates(df),
        "data_types": detect_data_types(df),
        "invalid_numeric_values": {},
        "numeric_type_mismatch": {},
        "negative_values": {},
        "inconsistent_text": {},
        "text_format_changes": {},
        "potential_outliers": {}
    }

    for column, rule in rules.items():

        if column not in df.columns:

            continue

        if rule.get("numeric"):

            report["invalid_numeric_values"][column] = (
                detect_invalid_numeric_values(df, column)
            )

            report["numeric_type_mismatch"][column] = (
                not pd.api.types.is_numeric_dtype(df[column])
            )

            report["potential_outliers"][column] = (
                detect_outliers(df, column)
            )

        if rule.get("non_negative"):

            report["negative_values"][column] = (
                detect_negative_values(df, column)
            )

        if rule.get("normalize_text"):

            report["inconsistent_text"][column] = (
                detect_inconsistent_text(df, column)
            )

            report["text_format_changes"][column] = (
                detect_text_format_changes(df, column)
            )

    return report