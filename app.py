import time
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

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
# Page Configuration
# ==========================================

st.set_page_config(
    page_title="DataFix AI",
    page_icon="🤖",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent

initialize_database()


# ==========================================
# Session State
# ==========================================

if "run" not in st.session_state:
    st.session_state.run = None


# ==========================================
# Data Quality Rules
# ==========================================

DEFAULT_RULES = {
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


# ==========================================
# Save Final Investigation
# ==========================================

def finalize_run():

    run = st.session_state.run

    result = run["result"]

    if result.get("__interrupt__"):
        return

    if run.get("saved"):
        return

    duration = (
        time.perf_counter() - run["start_time"]
    )

    try:

        save_investigation(
            run_id=run["run_id"],
            dataset_name=run["dataset_name"],
            mode=run["mode"],
            result=result,
            approvals=run["approvals"],
            duration_seconds=duration
        )

        run["saved"] = True

    except Exception as error:

        run["memory_error"] = type(error).__name__


# ==========================================
# Start Workflow
# ==========================================

def start_workflow(df, dataset_name, mode):

    run_id = uuid4().hex

    output_path = (
        ROOT
        / "data"
        / "output"
        / f"cleaned_{run_id}.csv"
    )

    rules = {
        column: rule
        for column, rule in DEFAULT_RULES.items()
        if column in df.columns
    }

    graph = build_graph(
        df,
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

    st.session_state.run = {
        "run_id": run_id,
        "dataset_name": dataset_name,
        "mode": mode,
        "original_df": df.copy(),
        "graph": graph,
        "config": config,
        "result": initial_state,
        "approvals": [],
        "start_time": time.perf_counter(),
        "saved": False
    }

    run = st.session_state.run

    try:

        run["result"] = graph.invoke(
            initial_state,
            config=config
        )

    except Exception as error:

        run["result"] = {
            "status": "workflow_error",
            "error": type(error).__name__
        }

    finalize_run()


# ==========================================
# Resume Workflow After Approval
# ==========================================

def resume_workflow(approved):

    run = st.session_state.run

    pause = run["result"]["__interrupt__"][0].value

    run["approvals"].append({
        "attempt": pause["attempt"],
        "approved": approved,
        "plan": pause["plan"],
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat()
    })

    try:

        run["result"] = run["graph"].invoke(
            Command(resume=approved),
            config=run["config"]
        )

    except Exception as error:

        run["result"] = {
            "status": "workflow_error",
            "error": type(error).__name__
        }

    finalize_run()


# ==========================================
# Display Verification Metrics
# ==========================================

def display_verification(report):

    st.subheader("Data Quality Comparison")

    col1, col2, col3, col4 = st.columns(4)

    metrics = [
        (
            col1,
            "Total Records",
            "rows_before",
            "rows_after"
        ),
        (
            col2,
            "Duplicates",
            "duplicates_before",
            "duplicates_after"
        ),
        (
            col3,
            "Invalid Numeric Values",
            "invalid_numeric_before",
            "invalid_numeric_after"
        ),
        (
            col4,
            "Negative Values",
            "negative_values_before",
            "negative_values_after"
        )
    ]

    for col, label, before_key, after_key in metrics:

        before = report.get(before_key, 0)
        after = report.get(after_key, 0)

        col.metric(
            label,
            after,
            delta=after - before,
            delta_color="off"
        )

    comparison = pd.DataFrame({
        "Before": [
            report.get("duplicates_before", 0),
            report.get("invalid_numeric_before", 0),
            report.get("negative_values_before", 0),
            report.get("missing_before", 0)
        ],
        "After": [
            report.get("duplicates_after", 0),
            report.get("invalid_numeric_after", 0),
            report.get("negative_values_after", 0),
            report.get("missing_after", 0)
        ]
    }, index=[
        "Duplicates",
        "Invalid Numeric",
        "Negative Values",
        "Missing Values"
    ])

    st.bar_chart(comparison)

    st.info(
        "Invalid values may become missing values "
        "during cleaning. Missing information and "
        "statistical outliers require manual review."
    )

    with st.expander("Full Verification Report"):
        st.json(report)


# ==========================================
# Sidebar
# ==========================================

with st.sidebar:

    st.title("🤖 DataFix AI")

    st.caption(
        "Autonomous Data Quality System"
    )

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Investigation History",
            "About"
        ]
    )

    st.divider()

    st.write("Technology Stack")

    st.caption(
        "Python · Pandas · Gemini · LangGraph "
        "· SQLite · Streamlit"
    )


# ==========================================
# Dashboard Page
# ==========================================

if page == "Dashboard":

    st.title("Data Quality Dashboard")

    st.write(
        "Investigate, repair and verify "
        "your datasets."
    )

    run = st.session_state.run

    # --------------------------------------
    # Dataset Selection
    # --------------------------------------

    if run is None:

        mode = st.radio(
            "Operating Mode",
            ["offline", "online"],
            horizontal=True
        )

        if mode == "offline":

            st.info(
                "Offline mode uses deterministic "
                "rules. No Gemini API is required."
            )

        else:

            st.warning(
                "Online mode sends the data quality "
                "profile to Gemini. Use non-sensitive "
                "demo data only."
            )

        source = st.radio(
            "Dataset Source",
            ["Sample Dataset", "Upload CSV"],
            horizontal=True
        )

        df = None

        try:

            if source == "Sample Dataset":

                dataset_name = "sample.csv"

                df = pd.read_csv(
                    ROOT / "data" / "sample.csv"
                )

            else:

                uploaded_file = st.file_uploader(
                    "Upload your CSV dataset",
                    type=["csv"]
                )

                if uploaded_file is not None:

                    if uploaded_file.size > 10 * 1024 * 1024:

                        st.error(
                            "Maximum file size is 10 MB."
                        )

                    else:

                        dataset_name = uploaded_file.name

                        df = pd.read_csv(uploaded_file)

        except Exception:

            st.error(
                "Unable to read the CSV dataset."
            )

        if df is not None:

            if df.empty:

                st.error("The dataset is empty.")

                st.stop()

            st.subheader("Dataset Preview")

            st.dataframe(
                df.head(100),
                use_container_width=True
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Records", len(df))

            col2.metric("Columns", len(df.columns))

            col3.metric(
                "Missing Values",
                int(df.isna().sum().sum())
            )

            col4.metric(
                "Duplicates",
                int(df.duplicated().sum())
            )

            applicable_rules = {
                col: rule
                for col, rule in DEFAULT_RULES.items()
                if col in df.columns
            }

            with st.expander("Applied Quality Rules"):

                st.json(applicable_rules)

                st.caption(
                    "Other columns are profiled, but "
                    "column-specific repair rules "
                    "are not enabled for them."
                )

            st.caption(
                "Investigation reports and cleaned "
                "files are stored locally."
            )

            if st.button(
                "Start Investigation",
                type="primary"
            ):

                with st.spinner(
                    "Analyzing dataset..."
                ):

                    start_workflow(
                        df,
                        dataset_name,
                        mode
                    )

                st.rerun()

    # --------------------------------------
    # Active Investigation
    # --------------------------------------

    else:

        result = run["result"]

        st.caption(
            f"Run ID: {run['run_id']}"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Mode",
            run["mode"].upper()
        )

        col2.metric(
            "Planning Attempts",
            result.get("attempts", 0)
        )

        col3.metric(
            "Status",
            result.get("status", "unknown")
        )

        if result.get("profile"):

            with st.expander("Data Quality Profile"):

                st.json(result["profile"])

        # ----------------------------------
        # Human Approval
        # ----------------------------------

        if result.get("__interrupt__"):

            pause = result["__interrupt__"][0].value

            plan = pause["plan"]

            st.subheader("Proposed Repair Plan")

            st.warning(
                "Human approval is required "
                "before modifying the dataset."
            )

            st.write(plan["summary"])

            actions = plan.get("actions", [])

            if actions:

                st.dataframe(
                    pd.DataFrame(actions),
                    use_container_width=True
                )

            else:

                st.info(
                    "No repair operations recommended."
                )

            if plan.get("unresolved_issues"):

                st.subheader("Issues for Manual Review")

                for issue in plan["unresolved_issues"]:

                    st.write(f"- {issue}")

            col1, col2 = st.columns(2)

            with col1:

                if st.button(
                    "Approve Repair",
                    type="primary",
                    use_container_width=True
                ):

                    with st.spinner(
                        "Executing and verifying repairs..."
                    ):

                        resume_workflow(True)

                    st.rerun()

            with col2:

                if st.button(
                    "Reject Repair",
                    use_container_width=True
                ):

                    resume_workflow(False)

                    st.rerun()

        # ----------------------------------
        # Successful Investigation
        # ----------------------------------

        elif result["status"] == "completed":

            st.success(
                "Data repair completed successfully!"
            )

            if result.get("verification"):

                display_verification(
                    result["verification"]
                )

            if result.get("execution_history"):

                st.subheader("Agent Execution History")

                st.dataframe(
                    pd.DataFrame(
                        result["execution_history"]
                    ),
                    use_container_width=True
                )

            st.subheader("Cleaned Dataset")

            output_path = Path(result["output_path"])

            if output_path.exists():

                cleaned_df = pd.read_csv(output_path)

                st.dataframe(
                    cleaned_df,
                    use_container_width=True
                )

                st.download_button(
                    label="Download Cleaned CSV",
                    data=output_path.read_bytes(),
                    file_name="cleaned_dataset.csv",
                    mime="text/csv"
                )

            else:

                st.error(
                    "Exported file could not be found."
                )

        # ----------------------------------
        # Cancelled Investigation
        # ----------------------------------

        elif result["status"] == "cancelled":

            st.warning(
                "Repair cancelled by the user. "
                "The original dataset is unchanged."
            )

        # ----------------------------------
        # Failed Investigation
        # ----------------------------------

        else:

            st.error(
                "Investigation could not be completed."
            )

            st.write(
                "Status:",
                result.get("status")
            )

            if result.get("feedback"):

                st.json(result["feedback"])

            if run["mode"] == "online":

                st.info(
                    "If Gemini is unavailable, "
                    "start another investigation "
                    "using offline mode."
                )

        # ----------------------------------
        # Start New Investigation
        # ----------------------------------

        if not result.get("__interrupt__"):

            if run.get("memory_error"):

                st.warning(
                    "Investigation history could not "
                    "be saved."
                )

            st.divider()

            if st.button("New Investigation"):

                st.session_state.run = None

                st.rerun()


# ==========================================
# Investigation History Page
# ==========================================

elif page == "Investigation History":

    st.title("Investigation History")

    stats = get_statistics()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Runs",
        stats["total_runs"]
    )

    col2.metric(
        "Successful",
        stats["successful_runs"]
    )

    col3.metric(
        "Cancelled",
        stats["cancelled_runs"]
    )

    col4.metric(
        "Failed",
        stats["failed_runs"]
    )

    history = get_recent_investigations(limit=100)

    if history:

        st.dataframe(
            pd.DataFrame(history),
            use_container_width=True
        )

        selected_run = st.selectbox(
            "Select Investigation",
            [run["run_id"] for run in history]
        )

        investigation = get_investigation(
            selected_run
        )

        if investigation:

            st.subheader("Investigation Details")

            st.json(investigation)

    else:

        st.info(
            "No investigations recorded yet."
        )


# ==========================================
# About Page
# ==========================================

elif page == "About":

    st.title("About DataFix AI")

    st.markdown("""
    ### Autonomous Data Quality System

    DataFix AI investigates and repairs
    structured datasets using an agentic workflow.

    ### Core Components

    - Data Profiling Agent
    - AI Planning Agent
    - Offline Planning Engine
    - Human-in-the-loop Approval
    - Repair Agent
    - Verification Agent
    - LangGraph Orchestration
    - SQLite Investigation Memory

    ### Technology Stack

    Python, Pandas, Gemini, LangChain,
    LangGraph, SQLite and Streamlit.
    """)