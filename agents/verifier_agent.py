import pandas as pd

from tools.profiling_tools import profile_dataset


def verifier_agent(before, after, rules, repair_plan):

    print("\n[Verification Agent] Started")

    issues = []

    before_report = profile_dataset(before, rules)
    after_report = profile_dataset(after, rules)

    actions = repair_plan["actions"]

    modified_columns = {
        action["column"]
        for action in actions
        if action.get("column") is not None
    }

    # ----------------------------------------
    # 1. Verify column integrity
    # ----------------------------------------

    if before.columns.tolist() != after.columns.tolist():

        issues.append(
            "Dataset columns were changed"
        )

        return {
            "passed": False,
            "issues": issues
        }

    # ----------------------------------------
    # 2. Verify row indexes
    # ----------------------------------------

    remove_duplicates_approved = any(
        action["tool"] == "remove_duplicates"
        for action in actions
    )

    if remove_duplicates_approved:

        expected_rows = (
            before.drop_duplicates(
                keep="first"
            ).index
        )

    else:

        expected_rows = before.index

    print(
        "[Verification Agent] Expected indexes:",
        expected_rows.tolist()
    )

    print(
        "[Verification Agent] Actual indexes:",
        after.index.tolist()
    )

    indexes_valid = after.index.equals(
        expected_rows
    )

    if not indexes_valid:

        issues.append(
            "Unexpected row deletion, addition or reordering"
        )

    # ----------------------------------------
    # 3. Verify unchanged columns
    # ----------------------------------------

    if indexes_valid:

        for column in before.columns:

            if column not in modified_columns:

                try:

                    pd.testing.assert_series_equal(
                        before.loc[after.index, column],
                        after[column],
                        check_dtype=False
                    )

                except AssertionError:

                    issues.append(
                        f"Unauthorized modification: {column}"
                    )

    # ----------------------------------------
    # 4. Verify approved cell transformations
    # ----------------------------------------

    if indexes_valid:

        expected = before.copy()

        for action in actions:

            tool = action["tool"]
            column = action.get("column")

            if tool == "remove_duplicates":

                expected = expected.drop_duplicates(
                    keep="first"
                ).copy()

            elif tool == "convert_to_numeric":

                expected[column] = pd.to_numeric(
                    expected[column],
                    errors="coerce"
                )

            elif tool == "invalidate_negative_values":

                expected[column] = expected[column].mask(
                    expected[column] < 0
                )

            elif tool == "normalize_text":

                expected[column] = (
                    expected[column]
                    .astype("string")
                    .str.strip()
                    .str.title()
                )

            else:

                issues.append(
                    f"Unsupported verification tool: {tool}"
                )

        for column in modified_columns:

            try:

                pd.testing.assert_series_equal(
                    expected[column],
                    after[column],
                    check_dtype=False,
                    check_exact=True
                )

            except AssertionError:

                issues.append(
                    f"Unexpected value changes in {column}"
                )

    # ----------------------------------------
    # 5. Verify individual repair operations
    # ----------------------------------------

    for action in actions:

        tool = action["tool"]
        column = action.get("column")

        if tool == "convert_to_numeric":

            if not pd.api.types.is_numeric_dtype(
                after[column]
            ):

                issues.append(
                    f"Numeric conversion failed: {column}"
                )

        elif tool == "invalidate_negative_values":

            remaining = after_report[
                "negative_values"
            ].get(column, 0)

            if remaining > 0:

                issues.append(
                    f"Negative values remain in {column}"
                )

        elif tool == "normalize_text":

            values = after[column].astype("string")

            expected_values = (
                values.str.strip().str.title()
            )

            if not values.equals(expected_values):

                issues.append(
                    f"Text normalization failed: {column}"
                )

    # ----------------------------------------
    # 6. Generate verification report
    # ----------------------------------------

    result = {

        "passed": len(issues) == 0,

        "issues": issues,

        "rows_before": len(before),

        "rows_after": len(after),

        "duplicates_before":
            before_report["duplicate_rows"],

        "duplicates_after":
            after_report["duplicate_rows"],

        "missing_before": sum(
            before_report["missing_values"].values()
        ),

        "missing_after": sum(
            after_report["missing_values"].values()
        ),

        "invalid_numeric_before": sum(
            before_report[
                "invalid_numeric_values"
            ].values()
        ),

        "invalid_numeric_after": sum(
            after_report[
                "invalid_numeric_values"
            ].values()
        ),

        "negative_values_before": sum(
            before_report["negative_values"].values()
        ),

        "negative_values_after": sum(
            after_report["negative_values"].values()
        ),

        "remaining_missing_values":
            after_report["missing_values"],

        "remaining_outliers":
            after_report["potential_outliers"],

        "remaining_inconsistent_text":
            after_report["inconsistent_text"]
    }

    # ----------------------------------------
    # 7. Display verification status
    # ----------------------------------------

    if result["passed"]:

        print(
            "[Verification Agent] Verification passed"
        )

    else:

        print(
            "[Verification Agent] Verification failed"
        )

        for issue in issues:

            print(f"[Verification Agent] Issue: {issue}")

    return result