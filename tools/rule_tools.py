import re
import pandas as pd


def is_protected_column(column):

    name = re.sub(
        r"[^a-z0-9]+",
        "_",
        str(column).lower()
    ).strip("_")

    protected_names = {
        "id",
        "email",
        "phone",
        "mobile",
        "password",
        "username",
        "pincode",
        "pin_code",
        "zip",
        "zip_code",
        "postal_code",
        "account_number",
        "sku",
        "code"
    }

    return (
        name in protected_names
        or name.endswith("_id")
        or name.startswith("id_")
        or name.endswith("_code")
    )


def detect_columns(df):

    report = {
        "numeric_columns": [],
        "text_columns": [],
        "protected_columns": [],
        "empty_columns": []
    }

    for column in df.columns:

        if is_protected_column(column):

            report["protected_columns"].append(column)

            continue

        values = df[column].dropna()

        if values.empty:

            report["empty_columns"].append(column)

            continue

        # Preserve values such as 00123
        text = values.astype("string")

        has_leading_zeros = text.str.fullmatch(
            r"[+-]?0\d+"
        ).fillna(False).any()

        if has_leading_zeros:

            report["protected_columns"].append(column)

            continue

        # Detect numeric candidates

        numeric_values = pd.to_numeric(
            values,
            errors="coerce"
        )

        numeric_ratio = (
            numeric_values.notna().mean()
        )

        if (
            numeric_ratio >= 0.8
            and not pd.api.types.is_bool_dtype(
                values
            )
        ):

            report["numeric_columns"].append(column)

        else:

            report["text_columns"].append(column)

    return report


def build_rules(
    numeric_columns,
    non_negative_columns,
    text_columns
):

    numeric_columns = set(numeric_columns)
    non_negative_columns = set(non_negative_columns)
    text_columns = set(text_columns)

    if not non_negative_columns.issubset(
        numeric_columns
    ):
        raise ValueError(
            "Non-negative columns must be numeric"
        )

    if numeric_columns & text_columns:
        raise ValueError(
            "A column cannot have both rule types"
        )

    rules = {}

    for column in sorted(numeric_columns):

        if is_protected_column(column):
            raise ValueError(
                f"Protected column: {column}"
            )

        rules[column] = {
            "numeric": True,
            "non_negative": (
                column in non_negative_columns
            ),
            "allow_imputation": False
        }

    for column in sorted(text_columns):

        if is_protected_column(column):
            raise ValueError(
                f"Protected column: {column}"
            )

        rules[column] = {
            "normalize_text": True,
            "allow_imputation": False
        }

    return rules