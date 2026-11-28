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

    # Remove exact duplicate records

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

        invalid_count = profile[
            "invalid_numeric_values"
        ].get(column, 0)

        negative_count = profile[
            "negative_values"
        ].get(column, 0)

        inconsistent = profile[
            "inconsistent_text"
        ].get(column, {})

        format_changes = profile.get(
            "text_format_changes", {}
        ).get(column, 0)

        type_mismatch = profile.get(
            "numeric_type_mismatch", {}
        ).get(column, False)

        # Numeric conversion

        if rule.get("numeric"):

            if invalid_count > 0 or type_mismatch:

                add_action(
                    "convert_to_numeric",
                    column,
                    "Numeric conversion required",
                    "high"
                )

        # Negative value repair

        if rule.get("non_negative"):

            if negative_count > 0:

                add_action(
                    "invalidate_negative_values",
                    column,
                    "Prohibited negative values detected",
                    "high"
                )

        # Text normalization

        if rule.get("normalize_text"):

            if inconsistent or format_changes > 0:

                add_action(
                    "normalize_text",
                    column,
                    "Text formatting requires normalization",
                    "medium"
                )

    # Missing values require manual review

    for column, count in profile["missing_values"].items():

        unresolved.append(
            f"{column}: {count} missing values require review"
        )

    # Outliers require manual review

    for column, count in profile["potential_outliers"].items():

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