from tools.cleaning_tools import TOOL_REGISTRY
from tools.rule_tools import detect_columns


def validate_action(df, action, rules):

    tool = action["tool"]
    column = action.get("column")

    if tool not in TOOL_REGISTRY:

        raise ValueError(f"Unknown tool: {tool}")

    if tool == "remove_duplicates":

        if column is not None:

            raise ValueError(
                "Duplicate removal does not require a column"
            )

        return

    if column not in df.columns:

        raise ValueError(
            f"Column does not exist: {column}"
        )

    protected = detect_columns(df)["protected_columns"]

    if column in protected:

        raise ValueError(
            f"Protected column cannot be modified: {column}"
        )

    rule = rules.get(column, {})

    if tool == "normalize_text":

        if not rule.get("normalize_text"):

            raise ValueError(
                f"Text normalization not allowed: {column}"
            )

    elif tool == "convert_to_numeric":

        if not rule.get("numeric"):

            raise ValueError(
                f"Numeric conversion not allowed: {column}"
            )

    elif tool == "invalidate_negative_values":

        if not rule.get("non_negative"):

            raise ValueError(
                f"Negative value repair not allowed: {column}"
            )

    elif tool in [
        "fill_missing_median",
        "fill_missing_mode"
    ]:

        raise ValueError(
            "Missing value imputation is disabled"
        )


def validate_plan(df, plan, rules):

    actions = plan["actions"]

    seen = set()

    for index, action in enumerate(actions):

        validate_action(df, action, rules)

        tool = action["tool"]
        column = action.get("column")

        key = (tool, column)

        if key in seen:

            raise ValueError(
                f"Repeated operation: {key}"
            )

        if tool == "remove_duplicates" and index != 0:

            raise ValueError(
                "Duplicate removal must be the first action"
            )

        if tool == "invalidate_negative_values":

            import pandas as pd

            if (
                not pd.api.types.is_numeric_dtype(df[column])
                and ("convert_to_numeric", column) not in seen
            ):

                raise ValueError(
                    f"Convert {column} to numeric first"
                )

        seen.add(key)