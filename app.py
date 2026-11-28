import time
import hashlib

from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from langgraph.types import Command

from workflow.graph import build_graph

from tools.rule_tools import (
    detect_columns,
    build_rules
)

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
# Save Investigation
# ==========================================

def finalize_run():

    run = st.session_state.run

    result = run["result"]

    if result.get("__interrupt__"):

        return

    if run.get("saved"):

        return

    duration = time.perf_counter() - run["start_time"]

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
# Start Investigation
# ==========================================

def start_workflow(df, dataset_name, mode, rules):

    run_id = uuid4().hex

    output_path = (
        ROOT
        / "data"
        / "output"
        / f"cleaned_{run_id}.csv"
    )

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
        "rules": rules,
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
            **initial_state,
            "status": "workflow_error",
            "error": type(error).__name__
        }

    finalize_run()


# ==========================================
# Resume Investigation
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

        previous_result = dict(run["result"])

        previous_result.pop("__interrupt__", None)

        run["result"] = {
            **previous_result,
            "status": "workflow_error",
            "error": type(error).__name__
        }

    finalize_run()


# ==========================================
# Display Dataset Metrics
# ==========================================

def display_dataset_metrics(df):

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        len(df)
    )

    col2.metric(
        "Total Columns",
        len(df.columns)
    )

    col3.metric(
        "Missing Values",
        int(df.isna().sum().sum())
    )

    col4.metric(
        "Duplicate Records",
        int(df.duplicated().sum())
    )


# ==========================================
# Dynamic Rule Configuration
# ==========================================

def configure_rules(df, is_sample, dataset_key):

    st.subheader("Configure Data Quality Rules")

    detected = detect_columns(df)

    eligible_columns = [
        column
        for column in df.columns
        if column not in detected["protected_columns"]
        and column not in detected["empty_columns"]
    ]

    with st.expander(
        "Automatic Column Detection",
        expanded=True
    ):

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Numeric Candidates",
            len(detected["numeric_columns"])
        )

        col2.metric(
            "Text Candidates",
            len(detected["text_columns"])
        )

        col3.metric(
            "Protected Columns",
            len(detected["protected_columns"])
        )

        st.write(
            "Suggested numeric columns:",
            detected["numeric_columns"]
        )

        st.write(
            "Suggested text columns:",
            detected["text_columns"]
        )

        st.write(
            "Protected columns:",
            detected["protected_columns"]
        )

        st.write(
            "Empty columns:",
            detected["empty_columns"]
        )

    st.caption(
        "Automatic detection provides suggestions. "
        "Select only rules appropriate for your dataset."
    )

    numeric_columns = st.multiselect(
        "Select Numeric Columns",
        options=eligible_columns,
        default=[
            col for col in ["age", "salary"]
            if is_sample and col in eligible_columns
        ],
        key=f"numeric_{dataset_key}",
        help="Invalid numeric values become missing."
    )

    non_negative_columns = st.multiselect(
        "Columns That Cannot Contain Negative Values",
        options=numeric_columns,
        default=[
            col for col in ["age"]
            if is_sample and col in numeric_columns
        ],
        key=f"negative_{dataset_key}_{tuple(numeric_columns)}",
        help="Select only columns where negatives are invalid."
    )

    text_options = [
        col for col in eligible_columns
        if col not in numeric_columns
    ]

    text_columns = st.multiselect(
        "Select Text Normalization Columns",
        options=text_options,
        default=[
            col for col in ["city"]
            if is_sample and col in text_options
        ],
        key=f"text_{dataset_key}_{tuple(numeric_columns)}",
        help=(
            "Trim whitespace and convert to title case. "
            "Do not select acronyms or case-sensitive fields."
        )
    )

    rules = build_rules(
        numeric_columns,
        non_negative_columns,
        text_columns
    )

    st.info(
        "Missing values will not be automatically filled. "
        "Potential outliers require manual review. "
        "Exact duplicate removal may be proposed."
    )

    with st.expander("Generated Data Quality Rules"):

        st.json(rules)

    return rules


# ==========================================
# Display Repair Plan
# ==========================================

def display_plan(plan):

    st.subheader("Proposed Repair Plan")

    st.write(
        plan.get("summary", "")
    )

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

    unresolved = plan.get("unresolved_issues", [])

    if unresolved:

        st.subheader("Issues for Manual Review")

        for issue in unresolved:

            st.write(f"- {issue}")


# ==========================================
# Display Verification Results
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
            "Invalid Numeric",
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
        "Invalid values may become missing values. "
        "Unknown information is preserved for manual review."
    )

    st.subheader("Remaining Data Quality Issues")

    missing = report.get(
        "remaining_missing_values", {}
    )

    outliers = {
        column: count
        for column, count in report.get(
            "remaining_outliers", {}
        ).items()
        if count > 0
    }

    col1, col2 = st.columns(2)

    with col1:

        st.write("Remaining Missing Values")

        if missing:

            st.dataframe(
                pd.DataFrame(
                    list(missing.items()),
                    columns=["Column", "Count"]
                ),
                use_container_width=True
            )

        else:

            st.success("No missing values detected.")

    with col2:

        st.write("Potential Outliers")

        if outliers:

            st.dataframe(
                pd.DataFrame(
                    list(outliers.items()),
                    columns=["Column", "Count"]
                ),
                use_container_width=True
            )

        else:

            st.success(
                "No potential outliers detected "
                "in configured numeric columns."
            )

    with st.expander("Full Verification Report"):

        st.json(report)


# ==========================================
# Sidebar Navigation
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

    st.subheader("Technology Stack")

    st.caption(
        "Python · Pandas · Gemini · LangGraph "
        "· SQLite · Streamlit"
    )

    st.divider()

    st.caption(
        "DataFix AI | Version 1.0"
    )


# ==========================================
# Dashboard
# ==========================================

if page == "Dashboard":

    st.title("Data Quality Dashboard")

    st.write(
        "Investigate, repair and verify "
        "your datasets."
    )

    run = st.session_state.run

    # ======================================
    # New Investigation
    # ======================================

    if run is None:

        mode = st.radio(
            "Operating Mode",
            ["offline", "online"],
            horizontal=True
        )

        if mode == "offline":

            st.info(
                "Offline mode uses deterministic rules. "
                "No Gemini API is required."
            )

        else:

            st.warning(
                "Online mode sends data quality profiles "
                "to Gemini. Use non-sensitive demo data only."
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

                sample_path = ROOT / "data" / "sample.csv"

                dataset_key = hashlib.sha256(
                    sample_path.read_bytes()
                ).hexdigest()[:12]

                df = pd.read_csv(sample_path)

            else:

                uploaded_file = st.file_uploader(
                    "Upload CSV Dataset",
                    type=["csv"]
                )

                if uploaded_file is not None:

                    if uploaded_file.size > 10 * 1024 * 1024:

                        st.error(
                            "Maximum file size is 10 MB."
                        )

                    else:

                        dataset_name = uploaded_file.name

                        dataset_key = hashlib.sha256(
                            uploaded_file.getvalue()
                        ).hexdigest()[:12]

                        df = pd.read_csv(
                            uploaded_file,
                            dtype="string",
                            keep_default_na=False,
                            na_values=[""]
                        )

        except Exception:

            st.error(
                "Unable to read the CSV dataset."
            )

        if df is not None:

            if df.empty:

                st.error("The dataset is empty.")

                st.stop()

            st.subheader("Dataset Preview")

            st.caption(
                f"Dataset: {dataset_name}"
            )

            st.dataframe(
                df.head(100),
                use_container_width=True
            )

            display_dataset_metrics(df)

            st.divider()

            rules = configure_rules(
                df,
                is_sample=source == "Sample Dataset",
                dataset_key=dataset_key
            )

            st.caption(
                "Investigation history and cleaned "
                "datasets are stored locally."
            )

            if st.button(
                "Start Investigation",
                type="primary",
                use_container_width=True
            ):

                with st.spinner(
                    "Analyzing dataset and generating repair plan..."
                ):

                    start_workflow(
                        df,
                        dataset_name,
                        mode,
                        rules
                    )

                st.rerun()

    # ======================================
    # Active Investigation
    # ======================================

    else:

        result = run["result"]

        st.caption(
            f"Run ID: {run['run_id']}"
        )

        st.write(
            "Dataset:", run["dataset_name"]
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

        with st.expander("Selected Quality Rules"):

            st.json(run["rules"])

        if result.get("profile"):

            with st.expander("Data Quality Profile"):

                st.json(result["profile"])

        # ==================================
        # Human Approval
        # ==================================

        if result.get("__interrupt__"):

            pause = result["__interrupt__"][0].value

            plan = pause["plan"]

            st.warning(
                "Human approval is required "
                "before executing repairs."
            )

            display_plan(plan)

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

        # ==================================
        # Successful Investigation
        # ==================================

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

            output_path = Path(
                result["output_path"]
            )

            if output_path.exists():

                cleaned_df = pd.read_csv(
                    output_path,
                    dtype="string",
                    keep_default_na=False,
                    na_values=[""]
                )

                st.subheader("Dataset Comparison")

                before_tab, after_tab = st.tabs([
                    "Original Dataset",
                    "Cleaned Dataset"
                ])

                with before_tab:

                    st.dataframe(
                        run["original_df"].head(100),
                        use_container_width=True
                    )

                with after_tab:

                    st.dataframe(
                        cleaned_df.head(100),
                        use_container_width=True
                    )

                st.download_button(
                    label="Download Cleaned CSV",
                    data=output_path.read_bytes(),
                    file_name=f"cleaned_{run['dataset_name']}",
                    mime="text/csv",
                    type="primary",
                    use_container_width=True
                )

            else:

                st.error(
                    "Exported dataset could not be found."
                )

        # ==================================
        # Cancelled Investigation
        # ==================================

        elif result["status"] == "cancelled":

            st.warning(
                "Repair cancelled by the user. "
                "Original dataset remains unchanged."
            )

        # ==================================
        # Failed Investigation
        # ==================================

        else:

            st.error(
                "Investigation could not be completed."
            )

            st.write(
                "Status:",
                result.get("status")
            )

            if result.get("error"):

                st.write(
                    "Error:",
                    result["error"]
                )

            if result.get("feedback"):

                st.json(result["feedback"])

            if run["mode"] == "online":

                st.info(
                    "If Gemini is unavailable, start "
                    "another investigation in offline mode."
                )

        # ==================================
        # Reset Investigation
        # ==================================

        if not result.get("__interrupt__"):

            if run.get("memory_error"):

                st.warning(
                    "Investigation history could not be saved."
                )

            st.divider()

            if st.button("New Investigation"):

                st.session_state.run = None

                st.rerun()


# ==========================================
# Investigation History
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

    history = get_recent_investigations(
        limit=100
    )

    if history:

        st.dataframe(
            pd.DataFrame(history),
            use_container_width=True
        )

        selected_run = st.selectbox(
            "Select Investigation",
            options=[
                run["run_id"]
                for run in history
            ]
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
    ## Autonomous Data Quality System

    DataFix AI is an agentic data investigation
    and repair platform.

    ### Features

    - Dynamic CSV upload
    - Automatic column detection
    - Custom data quality rules
    - AI-generated repair planning
    - Offline rule-based planning
    - Human-in-the-loop approval
    - Automated repair execution
    - Dataset verification
    - Before-and-after comparison
    - Persistent investigation history
    - Cleaned CSV downloads

    ### Technology Stack

    Python, Pandas, Gemini, LangChain,
    LangGraph, SQLite and Streamlit.
    """)