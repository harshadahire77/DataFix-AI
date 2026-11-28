import json
from pathlib import Path

import pandas as pd

from agents.repair_agent import repair_agent
from agents.verifier_agent import verifier_agent
from tools.profiling_tools import profile_dataset


def main():

    print("=" * 50)
    print("DataFix AI - Offline Testing Mode")
    print("No Gemini API required")
    print("=" * 50)

    root = Path(__file__).resolve().parent

    original_df = pd.read_csv(
        root / "data" / "sample.csv"
    )

    rules = {
        "age": {
            "numeric": True,
            "non_negative": True,
            "allow_imputation": False
        },
        "salary": {
            "numeric": True,
            "allow_imputation": False
        },
        "city": {
            "normalize_text": True
        }
    }

    # Generate profiling report

    profile = profile_dataset(original_df, rules)

    print("\nDATA QUALITY REPORT")
    print(json.dumps(profile, indent=4))

    # Fixed test plan instead of Gemini

    repair_plan = {
        "summary": "Offline repair test plan",

        "actions": [
            {
                "tool": "remove_duplicates",
                "column": None,
                "reason": "Remove identical rows",
                "priority": "high"
            },
            {
                "tool": "convert_to_numeric",
                "column": "age",
                "reason": "Convert invalid numeric values",
                "priority": "high"
            },
            {
                "tool": "invalidate_negative_values",
                "column": "age",
                "reason": "Negative ages are invalid",
                "priority": "high"
            },
            {
                "tool": "normalize_text",
                "column": "city",
                "reason": "Normalize city names",
                "priority": "medium"
            }
        ],

        "unresolved_issues": [
            "Missing ages require manual review",
            "Missing salary requires manual review",
            "Potential salary outlier requires review"
        ]
    }

    print("\nOFFLINE REPAIR PLAN")
    print(json.dumps(repair_plan, indent=4))

    approval = input(
        "\nApprove test repair plan? (yes/no): "
    ).strip().lower()

    if approval != "yes":
        print("Repair cancelled.")
        return

    # Execute repair

    cleaned_df, history = repair_agent(
        original_df,
        repair_plan,
        rules,
        approved=True
    )

    print("\nEXECUTION HISTORY")
    print(json.dumps(history, indent=4))

    # Verify repaired dataset

    verification = verifier_agent(
        original_df,
        cleaned_df,
        rules,
        repair_plan
    )

    print("\nVERIFICATION REPORT")
    print(json.dumps(verification, indent=4))

    # Export only if verification succeeds

    if verification["passed"]:

        output_dir = root / "data" / "output"

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        output_path = output_dir / "cleaned_offline.csv"

        cleaned_df.to_csv(
            output_path,
            index=False
        )

        print("\n" + "=" * 50)
        print("OFFLINE TEST SUCCESSFUL")
        print("=" * 50)

        print("\nCleaned Dataset:")
        print(cleaned_df.to_string(index=False))

        print(f"\nSaved to: {output_path}")

    else:

        print("\nOFFLINE TEST FAILED")

        print("Verification issues:")

        for issue in verification["issues"]:
            print("-", issue)


if __name__ == "__main__":
    main()