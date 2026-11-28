from tools.cleaning_tools import TOOL_REGISTRY


def validate_action(df, action, rules):

    tool = action["tool"]
    column = action.get("column")

    if tool not in TOOL_REGISTRY:
        raise ValueError(f"Unknown tool: {tool}")

    if tool == "remove_duplicates":
        if column is not None:
            raise ValueError(
                "Duplicate removal does not need a column"
            )
        return

    if column not in df.columns:
        raise ValueError(
            f"Column does not exist: {column}"
        )

    if column.lower() == "id":
        raise ValueError(
            "Identifier columns cannot be modified"
        )

    rule = rules.get(column, {})

    if tool == "normalize_text":
        if not rule.get("normalize_text"):
            raise ValueError(
                f"Text normalization not allowed for {column}"
            )

    elif tool == "convert_to_numeric":
        if not rule.get("numeric"):
            raise ValueError(
                f"Numeric conversion not allowed for {column}"
            )

    elif tool == "invalidate_negative_values":
        if not rule.get("non_negative"):
            raise ValueError(
                f"Negative values are not prohibited in {column}"
            )

    elif tool in [
        "fill_missing_median",
        "fill_missing_mode"
    ]:
        raise ValueError(
            "Imputation is disabled in the current MVP"
        )


def validate_plan(df, plan, rules):

    actions = plan["actions"]
    seen = set()

    for index, action in enumerate(actions):

        validate_action(df, action, rules)

        key = (
            action["tool"],
            action.get("column")
        )

        if key in seen:
            raise ValueError(
                f"Repeated operation: {key}"
            )

        seen.add(key)

        if action["tool"] == "remove_duplicates":
            if index != 0:
                raise ValueError(
                    "Duplicate removal must be the first action"
                )