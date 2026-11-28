def offline_planner(profile, rules):

    print("\n[Offline Planner] Started")

    actions = []
    unresolved = []

    def add_action(tool, column, reason, priority):
        actions.append({
            "tool": tool,
            "column": column,
            "reason": reason,
            "priority": priority
        })

    # Remove duplicate records

    if profile["duplicate_rows"] > 0:

        add_action(
            "remove_duplicates",
            None,
            "Identical duplicate records detected",
            "high"
        )

    # Analyze configured columns

    for column, rule in rules.items():

        if column not in profile["column_names"]:
            continue

        if column.lower() == "id":
            continue

        invalid_count = profile[
            "invalid_numeric_values"
        ].get(column, 0)

        negative_count = profile[
            "negative_values"
        ].get(column, 0)

        inconsistent = profile[
            "inconsistent_text"
        ].get(column, {})

        if rule.get("numeric"):

            dtype = profile["data_types"][column]

            if (
                invalid_count > 0
                or dtype in ["str", "string", "object"]
            ):

                add_action(
                    "convert_to_numeric",
                    column,
                    "Numeric conversion required",
                    "high"
                )

        if rule.get("non_negative"):

            if negative_count > 0:

                add_action(
                    "invalidate_negative_values",
                    column,
                    "Prohibited negative values detected",
                    "high"
                )

        if rule.get("normalize_text"):

            if inconsistent:

                add_action(
                    "normalize_text",
                    column,
                    "Inconsistent text formatting detected",
                    "medium"
                )

    # Preserve missing values

    for column, count in profile[
        "missing_values"
    ].items():

        unresolved.append(
            f"{column}: {count} missing values "
            "require manual review"
        )

    # Preserve potential outliers

    for column, count in profile[
        "potential_outliers"
    ].items():

        if count > 0:

            unresolved.append(
                f"{column}: {count} potential outliers "
                "require review"
            )

    plan = {
        "summary": "Deterministic offline repair plan",
        "actions": actions,
        "unresolved_issues": unresolved
    }

    print(
        f"[Offline Planner] Generated "
        f"{len(actions)} operations"
    )

    return plan