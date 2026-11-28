import argparse
import json
import time

from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone

import pandas as pd

from langgraph.types import Command

from workflow.graph import build_graph

from database.memory import (
    initialize_database,
    save_investigation,
    get_recent_investigations,
    get_investigation,
    get_statistics
)


# ==========================================
# Display Investigation History
# ==========================================

def show_history():

    history = get_recent_investigations()

    print("\n" + "=" * 55)
    print("DATAFIX AI - INVESTIGATION HISTORY")
    print("=" * 55)

    if not history:

        print("No investigations found.")

        return

    for run in history:

        print("\nRun ID:", run["run_id"])
        print("Dataset:", run["dataset_name"])
        print("Mode:", run["mode"])
        print("Status:", run["status"])
        print("Created:", run["created_at"])
        print("Attempts:", run["attempts"])

        duration = run["duration_seconds"]

        if duration is not None:

            print(
                f"Duration: {duration:.2f} seconds"
            )

        print("-" * 55)


# ==========================================
# Main Application
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="DataFix AI"
    )

    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run without Gemini API"
    )

    parser.add_argument(
        "--history",
        action="store_true",
        help="Show previous investigations"
    )

    parser.add_argument(
        "--stats",
        action="store_true",
        help="Show investigation statistics"
    )

    parser.add_argument(
        "--run-id",
        type=str,
        help="Retrieve a specific investigation"
    )

    args = parser.parse_args()

    # Initialize persistent memory

    initialize_database()

    # Handle history command

    if args.history:

        show_history()

        return

    # Handle statistics command

    if args.stats:

        stats = get_statistics()

        print("\nDATAFIX AI STATISTICS")

        print(json.dumps(stats, indent=4))

        return

    # Retrieve a specific investigation

    if args.run_id:

        investigation = get_investigation(
            args.run_id
        )

        if investigation is None:

            print("Investigation not found.")

        else:

            print(json.dumps(
                investigation,
                indent=4
            ))

        return

    # Select operating mode

    mode = (
        "offline"
        if args.offline
        else "online"
    )

    print("=" * 55)
    print("DATAFIX AI")
    print("LangGraph Autonomous Data Quality System")
    print("=" * 55)

    print(f"Operating mode: {mode.upper()}")

    root = Path(__file__).resolve().parent

    file_path = root / "data" / "sample.csv"

    run_id = uuid4().hex

    output_path = (
        root
        / "data"
        / "output"
        / f"cleaned_graph_{mode}_{run_id[:8]}.csv"
    )

    original_df = pd.read_csv(file_path)

    if original_df.empty:

        print("Dataset is empty.")

        return

    # Data quality rules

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

    # Build LangGraph workflow

    graph = build_graph(
        original_df,
        output_path
    )

    initial_state = {
        "mode": mode,
        "rules": rules,
        "attempts": 0,
        "max_attempts": 3,
        "approved": False,
        "status": "started"
    }

    config = {
        "configurable": {
            "thread_id": run_id
        }
    }

    # Track processing time and approval history

    start_time = time.perf_counter()

    approvals = []

    result = initial_state.copy()

    # ======================================
    # Execute Workflow
    # ======================================

    try:

        result = graph.invoke(
            initial_state,
            config=config
        )

        while result.get("__interrupt__"):

            pause = result["__interrupt__"][0].value

            print("\n" + "=" * 55)

            print("PROPOSED REPAIR PLAN")

            print("=" * 55)

            print(json.dumps(
                pause["plan"],
                indent=4
            ))

            decision = input(
                "\nApprove repair plan? (yes/no): "
            ).strip().lower()

            approved = decision == "yes"

            # Record approval decision

            approvals.append({
                "attempt": pause["attempt"],
                "approved": approved,
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),
                "plan": pause["plan"]
            })

            # Resume graph execution

            result = graph.invoke(
                Command(resume=approved),
                config=config
            )

    except KeyboardInterrupt:

        result["status"] = "cancelled"

        print("\nWorkflow interrupted by user.")

    except Exception as error:

        result["status"] = "workflow_error"

        print(
            "\nWorkflow execution error:",
            type(error).__name__
        )

    # Calculate total duration

    duration = (
        time.perf_counter() - start_time
    )

    # ======================================
    # Display Final Results
    # ======================================

    print("\n" + "=" * 55)

    print("FINAL WORKFLOW STATUS")

    print("=" * 55)

    print("Run ID:", run_id)
    print("Mode:", mode)
    print("Status:", result["status"])

    print(
        "Planning attempts:",
        result.get("attempts", 0)
    )

    print(
        f"Total duration: {duration:.2f} seconds"
    )

    if result.get("verification"):

        print("\nVERIFICATION REPORT")

        print(json.dumps(
            result["verification"],
            indent=4
        ))

    if result["status"] == "completed":

        print("\nDATA REPAIR SUCCESSFUL")

        print(
            "Saved to:",
            result["output_path"]
        )

    elif result["status"] == "cancelled":

        print("\nRepair cancelled by user.")

    elif result["status"] == "planning_error":

        print("\nAI planning failed.")

        print(
            "Try offline mode using:"
        )

        print("python main.py --offline")

    else:

        print("\nManual review required.")

    # ======================================
    # Save Investigation in SQLite
    # ======================================

    try:

        save_investigation(
            run_id=run_id,
            dataset_name=file_path.name,
            mode=mode,
            result=result,
            approvals=approvals,
            duration_seconds=duration
        )

    except Exception as error:

        print(
            "\n[Memory] Could not save investigation:",
            type(error).__name__
        )

    print("\nOriginal dataset remains unchanged.")


if __name__ == "__main__":
    main()