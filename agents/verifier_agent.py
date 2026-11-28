import pandas as pd

from tools.profiling_tools import profile_dataset


def verifier_agent(before, after, rules, repair_plan):

    print("\n[Verification Agent] Started")

    issues = []

    before_report = profile_dataset(before, rules)
    after_report = profile_dataset(after, rules)

    actions = repair_plan["actions"]

    # Verify column structure

    if before.columns.tolist() != after.columns.tolist():

        return {
            "passed": False,
            "issues": ["Dataset columns were changed"]
        }

    # Reconstruct expected approved transformations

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

    # Verify row indexes

    print(
        "[Verification Agent] Expected indexes:",
        expected.index.tolist()[:20]
    )

    print(
        "[Verification Agent] Actual indexes:",
        after.index.tolist()[:20]
    )

    if not expected.index.equals(after.index):

        issues.append(
            "Unexpected row deletion, addition or reordering"
        )

    else:

        # Verify all cell values and data types

        for column in expected.columns:

            try:

                pd.testing.assert_series_equal(
                    expected[column],
                    after[column],
                    check_dtype=True,
                    check_exact=True
                )

            except AssertionError:

                issues.append(
                    f"Unexpected changes in column: {column}"
                )

    # Generate verification report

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
            before_report["invalid_numeric_values"].values()
        ),

        "invalid_numeric_after": sum(
            after_report["invalid_numeric_values"].values()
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
            after_report["inconsistent_text"],

        "remaining_text_format_changes":
            after_report["text_format_changes"],

        "remaining_numeric_type_mismatch":
            after_report["numeric_type_mismatch"]
    }

    if result["passed"]:

        print("[Verification Agent] Verification passed")

    else:

        print("[Verification Agent] Verification failed")

        for issue in issues:

            print(f"[Verification Agent] Issue: {issue}")

    return result