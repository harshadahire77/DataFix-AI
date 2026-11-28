from tools.cleaning_tools import TOOL_REGISTRY
from tools.validation_tools import validate_plan


def repair_agent(df, repair_plan, rules, approved=False):

    print("\n[Repair Agent] Started")

    if not approved:
        raise PermissionError(
            "Repair plan requires human approval"
        )

    validate_plan(df, repair_plan, rules)

    cleaned_df = df.copy()

    execution_history = []

    for action in repair_plan["actions"]:

        tool_name = action["tool"]
        column = action.get("column")

        print(f"[Repair Agent] Executing: {tool_name}")

        if column:
            print(f"[Repair Agent] Column: {column}")

        rows_before = len(cleaned_df)

        # Select the AI-recommended tool
        tool_function = TOOL_REGISTRY[tool_name]

        # Execute the selected tool
        if tool_name == "remove_duplicates":

            cleaned_df = tool_function(cleaned_df)

        else:

            cleaned_df = tool_function(
                cleaned_df,
                column
            )

        rows_after = len(cleaned_df)

        execution_history.append({
            "tool": tool_name,
            "column": column,
            "reason": action["reason"],
            "status": "success",
            "rows_before": rows_before,
            "rows_after": rows_after
        })

        print("[Repair Agent] Operation completed")

    print("[Repair Agent] All operations completed")

    return cleaned_df, execution_history