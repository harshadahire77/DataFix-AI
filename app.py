import base64
import hashlib
import tempfile
import time

from html import escape
from io import BytesIO
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from langgraph.types import Command

from workflow.graph import build_graph
from tools.rule_tools import detect_columns, build_rules
from tools.profiling_tools import profile_dataset


# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

PUBLIC_DEMO = bool(
    globals().get("PUBLIC_DEMO", False)
)

st.set_page_config(
    page_title="DataFix AI | Intelligent Data Workspace",
    page_icon="🗄️",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent

CSS_PATH = ROOT / "assets" / "style.css"
LOGO_PATH = ROOT / "assets" / "logo.svg"

MAX_FILE_SIZE = 10 * 1024 * 1024

MAX_DEMO_HISTORY = 20


# ==========================================
# 2. LOCAL DATABASE IMPORTS
# ==========================================

if not PUBLIC_DEMO:

    from config import (
        get_model_candidates,
        allow_offline_fallback
    )

    from database.memory import (
        initialize_database,
        save_investigation,
        get_recent_investigations as db_recent,
        get_investigation as db_investigation,
        get_statistics as db_statistics
    )


# ==========================================
# 3. BRAND LOGO
# ==========================================

DEFAULT_LOGO = """
<svg xmlns="http://www.w3.org/2000/svg"
     viewBox="0 0 120 120">

    <defs>
        <linearGradient id="brand"
                        x1="0%" y1="0%"
                        x2="100%" y2="100%">
            <stop offset="0%" stop-color="#818CF8"/>
            <stop offset="100%" stop-color="#4338CA"/>
        </linearGradient>
    </defs>

    <rect x="3" y="3"
          width="114" height="114"
          rx="28"
          fill="url(#brand)"/>

    <g fill="none"
       stroke="#FFFFFF"
       stroke-width="5"
       stroke-linecap="round">

        <ellipse cx="56" cy="34"
                 rx="28" ry="12"/>

        <path d="M28 34 V78
                 C28 96 84 96 84 78
                 V34"/>

        <path d="M28 49
                 C28 65 84 65 84 49"/>

        <path d="M28 64
                 C28 80 84 80 84 64"/>

    </g>

    <circle cx="87" cy="82"
            r="22" fill="#101725"/>

    <circle cx="87" cy="82"
            r="18" fill="#2DD4BF"/>

    <path d="M78 82 L84 88 L97 75"
          fill="none"
          stroke="#101725"
          stroke-width="5"
          stroke-linecap="round"
          stroke-linejoin="round"/>

</svg>
"""


def load_logo():

    try:

        logo_bytes = LOGO_PATH.read_bytes()

    except OSError:

        logo_bytes = DEFAULT_LOGO.encode("utf-8")

    return base64.b64encode(
        logo_bytes
    ).decode("utf-8")


LOGO_BASE64 = load_logo()


# ==========================================
# 4. LOAD CUSTOM CSS
# ==========================================

if CSS_PATH.exists():

    st.html(
        f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>"
    )

else:

    st.warning("Custom stylesheet not found.")


st.html("""
<style>

.df-brand-logo {
    width: 49px;
    height: 49px;
    object-fit: contain;
    flex-shrink: 0;
    filter: drop-shadow(
        0 4px 10px rgba(99, 102, 241, 0.25)
    );
}

.df-brand {
    display: flex;
    align-items: center;
    gap: 12px;
}

.df-brand-title {
    font-size: 22px;
    font-weight: 750;
    letter-spacing: -0.8px;
}

.df-brand-subtitle {
    font-size: 10px;
    letter-spacing: 1.3px;
    color: #94A3B8;
}

[data-testid="stSidebar"] .stButton button {
    justify-content: flex-start !important;
    text-align: left !important;
}

[data-testid="stSidebar"] .stButton button p {
    text-align: left !important;
    width: 100%;
}

.df-breadcrumb {
    color: #94A3B8 !important;
}

.block-container {
    padding-top: 4rem;
}

</style>
""")


# ==========================================
# 5. DEFAULT QUALITY RULES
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
        "normalize_text": True,
        "allow_imputation": False
    }
}


PAGES = {
    "Overview": "dashboard",
    "Datasets": "database",
    "AI Investigation": "account_tree",
    "Repair Center": "build",
    "Verification": "verified_user",
    "History": "history",
    "Settings": "settings"
}


# ==========================================
# 6. SESSION STATE
# ==========================================

defaults = {
    "df_page": "Overview",
    "df_run": None,
    "df_draft": None,
    "df_mode": "offline",
    "df_max_attempts": 3,
    "demo_history": []
}

for key, value in defaults.items():

    if key not in st.session_state:

        st.session_state[key] = value


if PUBLIC_DEMO:

    st.session_state.df_mode = "offline"

    st.session_state.df_max_attempts = 1


# ==========================================
# 7. DATABASE INITIALIZATION
# ==========================================

DATABASE_READY = False

if not PUBLIC_DEMO:

    try:

        initialize_database()

        DATABASE_READY = True

    except Exception:

        DATABASE_READY = False


# ==========================================
# 8. HISTORY ABSTRACTION
# ==========================================

def get_recent_investigations(limit=10):

    if PUBLIC_DEMO:

        return list(
            reversed(st.session_state.demo_history)
        )[:limit]

    return db_recent(limit=limit)


def get_investigation(run_id):

    if PUBLIC_DEMO:

        for record in st.session_state.demo_history:

            if record["run_id"] == run_id:

                return record

        return None

    return db_investigation(run_id)


def get_statistics():

    if not PUBLIC_DEMO:

        return db_statistics()

    records = st.session_state.demo_history

    successful = sum(
        record["status"] == "completed"
        for record in records
    )

    cancelled = sum(
        record["status"] == "cancelled"
        for record in records
    )

    return {
        "total_runs": len(records),

        "successful_runs": successful,

        "cancelled_runs": cancelled,

        "failed_runs": (
            len(records)
            - successful
            - cancelled
        ),

        "average_duration": (
            sum(
                record["duration_seconds"]
                for record in records
            ) / len(records)
            if records else 0
        )
    }


# ==========================================
# 9. UI COMPONENTS
# ==========================================

def go_to(page):

    st.session_state.df_page = page

    st.rerun()


def brand_block(subtitle="INTELLIGENT WORKSPACE"):

    st.html(f"""
        <div class="df-brand">

            <img
                src="data:image/svg+xml;base64,{LOGO_BASE64}"
                class="df-brand-logo"
                alt="DataFix AI Logo"
            />

            <div>

                <div class="df-brand-title">
                    DataFix AI
                </div>

                <div class="df-brand-subtitle">
                    {escape(subtitle)}
                </div>

            </div>

        </div>
    """)


def page_header(title, description):

    st.html(f"""
        <div class="df-breadcrumb">
            Workspace / {escape(title)}
        </div>

        <div class="df-page-title">
            {escape(title)}
        </div>

        <div class="df-page-subtitle">
            {escape(description)}
        </div>
    """)


def hero(label, title, description):

    st.html(f"""
        <div class="df-hero">

            <div class="df-hero-label">
                {escape(label)}
            </div>

            <div class="df-hero-title">
                {escape(title)}
            </div>

            <div class="df-hero-description">
                {escape(description)}
            </div>

        </div>
    """)


def agent_card(
    name,
    description,
    status,
    style=""
):

    if style not in {
        "", "done", "waiting", "failed"
    }:

        style = ""

    st.html(f"""
        <div class="df-agent {style}">

            <div class="df-agent-row">

                <div class="df-agent-name">
                    {escape(str(name))}
                </div>

                <span class="df-status {style}">
                    {escape(str(status))}
                </span>

            </div>

            <div class="df-agent-detail">
                {escape(str(description))}
            </div>

        </div>
    """)


def footer():

    mode_label = (
        "Public Demo"
        if PUBLIC_DEMO
        else "Intelligent Data Workspace"
    )

    st.html(f"""
        <div class="df-footer">
            DataFix AI · {mode_label}
            · Individual Project · v1.0
        </div>
    """)


def status_label(status):

    labels = {
        "idle": "Idle",
        "started": "Started",
        "profiled": "Profiled",
        "plan_ready": "Awaiting Approval",
        "approved": "Approved",
        "repaired": "Repaired",
        "verified": "Verified",
        "completed": "Completed",
        "cancelled": "Cancelled",
        "manual_review": "Manual Review",
        "planning_error": "Planning Error",
        "workflow_error": "Workflow Error"
    }

    return labels.get(
        status,
        str(status).replace("_", " ").title()
    )


def get_status(run):

    if run is None:

        return "idle"

    return run["result"].get(
        "status", "unknown"
    )


def is_pending(run):

    return bool(
        run
        and run["result"].get("__interrupt__")
    )


def get_plan(run):

    if run is None:

        return {}

    if is_pending(run):

        pause = run["result"]["__interrupt__"][0].value

        return pause["plan"]

    return run["result"].get(
        "repair_plan", {}
    )


def planner_source(run):

    if run is None:

        return "Not started"

    plan = get_plan(run)

    source = plan.get("planner_source")

    if source == "gemini":

        return plan.get("model_used") or "Gemini"

    if source == "offline_fallback":

        return "Offline fallback"

    if source == "offline":

        return "Offline rules"

    if run["mode"] == "offline" and plan:

        return "Offline rules"

    return "Not confirmed"


def add_event(run, message):

    timestamp = datetime.now().strftime(
        "%H:%M:%S"
    )

    run["events"].append(
        f"[{timestamp}] {message}"
    )


# ==========================================
# 10. DATASET MANAGEMENT
# ==========================================

def load_draft(
    raw_data,
    dataset_name,
    is_sample=False
):

    if PUBLIC_DEMO and not is_sample:

        raise PermissionError(
            "Public demo supports synthetic data only."
        )

    if len(raw_data) > MAX_FILE_SIZE:

        raise ValueError(
            "Maximum dataset size is 10 MB."
        )

    df = pd.read_csv(
        BytesIO(raw_data),
        dtype="string",
        keep_default_na=False,
        na_values=[""]
    )

    if df.empty:

        raise ValueError(
            "The dataset contains no records."
        )

    detected = detect_columns(df)

    eligible = [
        column
        for column in df.columns
        if column not in detected["protected_columns"]
        and column not in detected["empty_columns"]
    ]

    rules = {}

    if is_sample:

        rules = {
            column: rule.copy()
            for column, rule in DEFAULT_RULES.items()
            if column in eligible
        }

    dataset_key = (
        hashlib.sha256(raw_data).hexdigest()[:12]
        + "_"
        + uuid4().hex[:8]
    )

    st.session_state.df_draft = {
        "df": df,
        "name": dataset_name,
        "key": dataset_key,
        "is_sample": is_sample,
        "rules": rules
    }


def load_sample():

    sample_path = ROOT / "data" / "sample.csv"

    load_draft(
        sample_path.read_bytes(),
        "sample.csv",
        is_sample=True
    )


if st.session_state.df_draft is None:

    try:

        load_sample()

    except Exception:

        st.warning(
            "Sample dataset could not be loaded."
        )


# ==========================================
# 11. INVESTIGATION HISTORY
# ==========================================

def finalize_run(run):

    if is_pending(run):

        return

    if run.get("saved"):

        return

    duration = (
        time.perf_counter()
        - run["start_time"]
    )

    if PUBLIC_DEMO:

        result = run["result"]

        record = {
            "run_id": run["run_id"],

            "dataset_name": run["dataset_name"],

            "mode": "offline",

            "status": result.get(
                "status", "unknown"
            ),

            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "duration_seconds": duration,

            "attempts": result.get(
                "attempts", 0
            ),

            "profile": result.get(
                "profile", {}
            ),

            "repair_plan": result.get(
                "repair_plan", {}
            ),

            "verification": result.get(
                "verification", {}
            ),

            "execution_history": result.get(
                "execution_history", []
            ),

            "approvals": run["approvals"].copy()
        }

        st.session_state.demo_history.append(
            record
        )

        st.session_state.demo_history = (
            st.session_state.demo_history[
                -MAX_DEMO_HISTORY:
            ]
        )

        run["saved"] = True

        add_event(
            run,
            "Investigation saved to session history."
        )

        return

    try:

        save_investigation(
            run_id=run["run_id"],
            dataset_name=run["dataset_name"],
            mode=run["mode"],
            result=run["result"],
            approvals=run["approvals"],
            duration_seconds=duration
        )

        run["saved"] = True

        run.pop("memory_error", None)

        add_event(
            run,
            "Investigation saved to SQLite."
        )

    except Exception as error:

        run["memory_error"] = type(error).__name__

        add_event(
            run,
            "Investigation history could not be saved."
        )


def record_result(run):

    result = run["result"]

    plan = get_plan(run)

    attempt = result.get("attempts", 0)

    if plan:

        recorded = any(
            item["attempt"] == attempt
            for item in run["plan_history"]
        )

        if not recorded:

            run["plan_history"].append({
                "attempt": attempt,
                "plan": plan
            })

    if is_pending(run):

        add_event(
            run,
            f"Plan {attempt} ready. Human approval required."
        )

        add_event(
            run,
            f"Planner source: {planner_source(run)}"
        )

    else:

        add_event(
            run,
            "Workflow status: "
            + status_label(get_status(run))
        )

        if result.get(
            "verification", {}
        ).get("passed"):

            add_event(
                run,
                "Verification passed."
            )

        if get_status(run) == "completed":

            add_event(
                run,
                "Cleaned dataset exported."
            )


# ==========================================
# 12. PUBLIC DEMO OUTPUT MANAGEMENT
# ==========================================

def finalize_demo_output(run):

    if not PUBLIC_DEMO:

        return

    if is_pending(run):

        return

    temp_dir = run.get("temp_dir")

    if temp_dir is None:

        return

    try:

        if get_status(run) == "completed":

            run["csv_bytes"] = (
                run["output_path"].read_bytes()
            )

    except OSError:

        run["result"]["status"] = "workflow_error"

        run["result"]["error"] = (
            "Demo CSV export could not be read."
        )

    finally:

        temp_dir.cleanup()

        run["temp_dir"] = None


# ==========================================
# 13. LANGGRAPH WORKFLOW
# ==========================================

def start_workflow():

    draft = st.session_state.df_draft

    if draft is None:

        return

    if st.session_state.df_run is not None:

        return

    if PUBLIC_DEMO and not draft["is_sample"]:

        st.error(
            "Public demo supports synthetic data only."
        )

        return

    df = draft["df"]

    run_id = uuid4().hex

    mode = (
        "offline"
        if PUBLIC_DEMO
        else st.session_state.df_mode
    )

    temp_dir = None

    if PUBLIC_DEMO:

        temp_dir = tempfile.TemporaryDirectory(
            prefix="datafix_demo_"
        )

        output_path = (
            Path(temp_dir.name)
            / f"cleaned_{run_id}.csv"
        )

    else:

        output_path = (
            ROOT
            / "data"
            / "output"
            / f"cleaned_{run_id}.csv"
        )

    rules = {
        column: rule.copy()
        for column, rule in draft["rules"].items()
    }

    initial_state = {
        "mode": mode,

        "rules": rules,

        "attempts": 0,

        "max_attempts": (
            1 if PUBLIC_DEMO
            else st.session_state.df_max_attempts
        ),

        "approved": False,

        "status": "started"
    }

    run = {
        "run_id": run_id,

        "dataset_name": draft["name"],

        "mode": mode,

        "rules": rules,

        "original_df": df.copy(deep=True),

        "output_path": output_path,

        "temp_dir": temp_dir,

        "csv_bytes": None,

        "config": {
            "configurable": {
                "thread_id": run_id
            }
        },

        "result": initial_state,

        "approvals": [],

        "events": [],

        "plan_history": [],

        "start_time": time.perf_counter(),

        "saved": False
    }

    st.session_state.df_run = run

    add_event(
        run,
        f"Investigation started in {mode} mode."
    )

    try:

        run["graph"] = build_graph(
            df,
            output_path
        )

        run["result"] = run["graph"].invoke(
            initial_state,
            config=run["config"]
        )

    except Exception as error:

        run["result"] = {
            **initial_state,
            "status": "workflow_error",
            "error": type(error).__name__
        }

    finalize_demo_output(run)

    record_result(run)

    finalize_run(run)


def resume_workflow(approved):

    run = st.session_state.df_run

    if not is_pending(run):

        return

    pause = run["result"]["__interrupt__"][0].value

    run["approvals"].append({
        "attempt": pause["attempt"],

        "approved": approved,

        "plan": pause["plan"],

        "timestamp": datetime.now(
            timezone.utc
        ).isoformat()
    })

    add_event(
        run,
        "Human decision: "
        + ("approved" if approved else "rejected")
    )

    try:

        run["result"] = run["graph"].invoke(
            Command(resume=approved),
            config=run["config"]
        )

    except Exception as error:

        previous = dict(run["result"])

        previous.pop("__interrupt__", None)

        run["result"] = {
            **previous,
            "status": "workflow_error",
            "error": type(error).__name__
        }

    finalize_demo_output(run)

    record_result(run)

    finalize_run(run)


def new_investigation():

    run = st.session_state.df_run

    if is_pending(run):

        return

    if run and run.get("temp_dir"):

        run["temp_dir"].cleanup()

    st.session_state.df_run = None

    go_to("Datasets")


# ==========================================
# 14. DYNAMIC QUALITY RULES
# ==========================================

def configure_rules(draft):

    df = draft["df"]

    detected = detect_columns(df)

    dataset_key = draft["key"]

    previous = draft["rules"]

    eligible = [
        column
        for column in df.columns
        if column not in detected["protected_columns"]
        and column not in detected["empty_columns"]
    ]

    st.subheader(
        "Automatic column detection"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Numeric candidates",
        len(detected["numeric_columns"])
    )

    c2.metric(
        "Text candidates",
        len(detected["text_columns"])
    )

    c3.metric(
        "Protected columns",
        len(detected["protected_columns"])
    )

    with st.expander(
        "View column classifications"
    ):

        st.write(
            "Numeric candidates:",
            detected["numeric_columns"]
        )

        st.write(
            "Text candidates:",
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

    st.subheader("Quality rules")

    st.caption(
        "Select transformations appropriate "
        "for your dataset."
    )

    numeric_columns = st.multiselect(
        "Numeric columns",

        options=eligible,

        default=[
            c for c in eligible
            if previous.get(c, {}).get("numeric")
        ],

        key=f"numeric_{dataset_key}",

        help=(
            "Invalid numeric values become missing."
        )
    )

    non_negative_columns = st.multiselect(
        "Non-negative columns",

        options=numeric_columns,

        default=[
            c for c in numeric_columns
            if previous.get(c, {}).get("non_negative")
        ],

        key=(
            f"negative_{dataset_key}_"
            f"{tuple(numeric_columns)}"
        ),

        help=(
            "Select columns where negatives are invalid."
        )
    )

    text_options = [
        c for c in eligible
        if c not in numeric_columns
    ]

    text_columns = st.multiselect(
        "Text normalization columns",

        options=text_options,

        default=[
            c for c in text_options
            if previous.get(c, {}).get("normalize_text")
        ],

        key=(
            f"text_{dataset_key}_"
            f"{tuple(numeric_columns)}"
        ),

        help=(
            "Trims whitespace and converts text "
            "to title case. Avoid acronyms."
        )
    )

    draft["rules"] = build_rules(
        numeric_columns,
        non_negative_columns,
        text_columns
    )

    with st.expander(
        "View generated rules"
    ):

        st.json(draft["rules"])

    st.info(
        "Missing values are not automatically filled. "
        "Potential outliers require manual review."
    )


# ==========================================
# 15. CHARTS AND ANALYTICS
# ==========================================

def chart_theme(fig, height=320):

    fig.update_layout(
        template="plotly_dark",

        paper_bgcolor="#141d2e",

        plot_bgcolor="#141d2e",

        font={
            "color": "#cbd5e1",
            "size": 12
        },

        margin={
            "l": 25,
            "r": 25,
            "t": 45,
            "b": 30
        },

        height=height,

        legend={
            "orientation": "h",
            "y": 1.12
        }
    )

    fig.update_yaxes(
        gridcolor="#29374b",
        zerolinecolor="#334155",
        rangemode="tozero"
    )

    fig.update_xaxes(
        showgrid=False
    )

    return fig


def show_chart(fig):

    st.plotly_chart(
        fig,

        use_container_width=True,

        theme=None,

        config={
            "displaylogo": False,
            "responsive": True
        }
    )


def quality_chart(profile):

    categories = [
        "Duplicates",
        "Missing",
        "Invalid numeric",
        "Negative",
        "Text formatting"
    ]

    values = [
        profile.get("duplicate_rows", 0),

        sum(
            profile.get(
                "missing_values", {}
            ).values()
        ),

        sum(
            profile.get(
                "invalid_numeric_values", {}
            ).values()
        ),

        sum(
            profile.get(
                "negative_values", {}
            ).values()
        ),

        sum(
            profile.get(
                "text_format_changes", {}
            ).values()
        )
    ]

    fig = go.Figure(
        go.Bar(
            x=categories,

            y=values,

            marker_color=[
                "#818cf8",
                "#38bdf8",
                "#f87171",
                "#fbbf24",
                "#2dd4bf"
            ],

            text=values,

            textposition="outside",

            cliponaxis=False
        )
    )

    fig.update_yaxes(
        title="Detected issues"
    )

    show_chart(
        chart_theme(fig)
    )


def comparison_chart(report):

    categories = [
        "Duplicates",
        "Invalid numeric",
        "Negative values",
        "Missing values"
    ]

    before = [
        report.get("duplicates_before", 0),
        report.get("invalid_numeric_before", 0),
        report.get("negative_values_before", 0),
        report.get("missing_before", 0)
    ]

    after = [
        report.get("duplicates_after", 0),
        report.get("invalid_numeric_after", 0),
        report.get("negative_values_after", 0),
        report.get("missing_after", 0)
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name="Before repair",

            x=categories,

            y=before,

            marker_color="#64748b"
        )
    )

    fig.add_trace(
        go.Bar(
            name="After repair",

            x=categories,

            y=after,

            marker_color="#818cf8"
        )
    )

    fig.update_layout(
        barmode="group"
    )

    show_chart(
        chart_theme(fig, 350)
    )


def dataset_metrics(df):

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total records",
        f"{len(df):,}"
    )

    c2.metric(
        "Columns",
        len(df.columns)
    )

    c3.metric(
        "Missing values",
        int(df.isna().sum().sum())
    )

    c4.metric(
        "Duplicate records",
        int(df.duplicated().sum())
    )


def statistics_metrics(stats):

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total runs",
        stats["total_runs"]
    )

    c2.metric(
        "Successful",
        stats["successful_runs"]
    )

    c3.metric(
        "Cancelled",
        stats["cancelled_runs"]
    )

    c4.metric(
        "Failed / Review",
        stats["failed_runs"]
    )


# ==========================================
# 16. AGENT MISSION CONTROL
# ==========================================

def mission_control(run):

    if run is None:

        agent_card(
            "01 · Profiler Agent",
            "Analyzes dataset quality.",
            "READY"
        )

        agent_card(
            "02 · Planning Agent",
            "Generates an authorized repair plan.",
            "STANDBY"
        )

        agent_card(
            "03 · Human Approval",
            "Requires explicit authorization.",
            "STANDBY"
        )

        agent_card(
            "04 · Repair Agent",
            "Executes approved cleaning tools.",
            "STANDBY"
        )

        agent_card(
            "05 · Verification Agent",
            "Validates repaired dataset integrity.",
            "STANDBY"
        )

        return

    result = run["result"]

    status = get_status(run)

    pending = is_pending(run)

    profile_available = bool(
        result.get("profile")
    )

    plan = get_plan(run)

    report = result.get(
        "verification", {}
    )

    completed = status == "completed"

    cancelled = status == "cancelled"

    approved = result.get(
        "approved", False
    )

    # Profiler Agent

    agent_card(
        "01 · Profiler Agent",

        "Dataset quality profile generation.",

        "COMPLETED"
        if profile_available
        else "NOT CONFIRMED",

        "done"
        if profile_available
        else ""
    )

    # Planning Agent

    if status == "planning_error":

        agent_card(
            "02 · Planning Agent",
            "The planner could not generate a repair plan.",
            "FAILED",
            "failed"
        )

    elif pending or plan:

        agent_card(
            "02 · Planning Agent",

            f"Source: {planner_source(run)}",

            "PLAN READY"
            if pending
            else "PLAN GENERATED",

            "done"
            if pending or completed
            else ""
        )

    else:

        agent_card(
            "02 · Planning Agent",
            "Repair planning status.",
            "NOT CONFIRMED"
        )

    # Human Approval

    if pending:

        agent_card(
            "03 · Human Approval",
            "Review the proposed repair plan.",
            "AWAITING DECISION",
            "waiting"
        )

    elif cancelled:

        agent_card(
            "03 · Human Approval",
            "The user rejected this plan.",
            "REJECTED",
            "failed"
        )

    elif approved:

        agent_card(
            "03 · Human Approval",
            "User authorized the repair plan.",
            "APPROVED",
            "done"
        )

    else:

        agent_card(
            "03 · Human Approval",
            "No current approval.",
            "PENDING"
        )

    # Repair Agent

    repair_confirmed = (
        completed
        or bool(report)
        or status in {"repaired", "verified"}
    )

    if repair_confirmed and not pending:

        agent_card(
            "04 · Repair Agent",
            "Approved cleaning operations processed.",
            "COMPLETED",
            "done"
        )

    else:

        agent_card(
            "04 · Repair Agent",

            "Executes only approved operations.",

            "NOT EXECUTED"
            if pending or cancelled
            else "NOT CONFIRMED"
        )

    # Verification Agent

    if completed or report.get("passed"):

        agent_card(
            "05 · Verification Agent",
            "Dataset integrity checks passed.",
            "VERIFIED",
            "done"
        )

    elif report:

        agent_card(
            "05 · Verification Agent",
            "Quality issues require further investigation.",
            "FAILED",
            "failed"
        )

    else:

        agent_card(
            "05 · Verification Agent",
            "Awaiting completed repair.",
            "PENDING"
        )


# ==========================================
# 17. PROFESSIONAL SIDEBAR
# ==========================================

with st.sidebar:

    brand_block()

    st.html("""
        <div class="df-nav-label">
            WORKSPACE
        </div>
    """)

    for page_name, icon in PAGES.items():

        selected = (
            st.session_state.df_page == page_name
        )

        if st.button(
            page_name,

            icon=f":material/{icon}:",

            key=f"navigation_{page_name}",

            type=(
                "primary"
                if selected
                else "secondary"
            ),

            use_container_width=True
        ):

            go_to(page_name)

    st.divider()

    st.html("""
        <div class="df-nav-label">
            OPERATING MODE
        </div>
    """)

    if PUBLIC_DEMO:

        st.success(
            "Public Demo Mode"
        )

        st.caption(
            "Offline planning · Synthetic data only"
        )

    else:

        st.radio(
            "Mode for next investigation",

            ["offline", "online"],

            key="df_mode",

            format_func=lambda mode: (
                "Offline · Rule-based"
                if mode == "offline"
                else "Online · Gemini AI"
            )
        )

        if st.session_state.df_mode == "online":

            st.caption(
                "Use non-sensitive synthetic data."
            )

    st.divider()

    current_run = st.session_state.df_run

    if current_run:

        st.caption(
            "CURRENT INVESTIGATION"
        )

        st.text(
            current_run["dataset_name"]
        )

        st.caption(
            status_label(
                get_status(current_run)
            )
        )

    else:

        st.caption(
            "No active investigation"
        )

    if PUBLIC_DEMO:

        st.caption(
            "Session-isolated investigation history"
        )

    elif DATABASE_READY:

        st.caption(
            "SQLite storage available"
        )

    else:

        st.warning(
            "SQLite storage unavailable"
        )

    st.caption(
        "DataFix AI · Public Demo · v1.0"
        if PUBLIC_DEMO
        else "DataFix AI · Local workspace · v1.0"
    )

    if PUBLIC_DEMO:

        st.link_button(
            "View Source Code",

            "https://github.com/harshadahire77/DataFix-AI",

            icon=":material/code:",

            use_container_width=True
        )


# ==========================================
# 18. PAGE ROUTING
# ==========================================

page = st.session_state.df_page

run = st.session_state.df_run

draft = st.session_state.df_draft


# ==========================================
# 19. OVERVIEW DASHBOARD
# ==========================================

if page == "Overview":

    page_header(
        "Data Quality Overview",
        "Monitor dataset integrity and investigation activity."
    )

    hero(
        "AGENTIC DATA QUALITY PLATFORM",

        "Turn unreliable data into trusted data.",

        "Investigate data quality issues, review safe "
        "repair plans and verify the final dataset "
        "through an intelligent multi-agent workflow."
    )

    if PUBLIC_DEMO:

        st.caption(
            "Public demo · Real repair workflow "
            "· Synthetic data · Offline planning"
        )

    c1, c2 = st.columns(2)

    with c1:

        if st.button(
            "Open Dataset Workspace",

            icon=":material/database:",

            type="primary",

            use_container_width=True
        ):

            go_to("Datasets")

    with c2:

        if st.button(
            "Open Mission Control",

            icon=":material/account_tree:",

            use_container_width=True
        ):

            go_to("AI Investigation")

    if run:

        df = run["original_df"]

        active_rules = run["rules"]

        profile = run["result"].get(
            "profile"
        )

        dataset_name = run["dataset_name"]

    elif draft:

        df = draft["df"]

        active_rules = draft["rules"]

        profile = None

        dataset_name = draft["name"]

    else:

        df = None

        profile = None

        active_rules = {}

        dataset_name = "No dataset"

    if df is not None:

        st.text(
            f"Dataset overview: {dataset_name}"
        )

        dataset_metrics(df)

        st.divider()

        left, right = st.columns(
            [1.3, 1]
        )

        with left:

            st.subheader(
                "Data quality analysis"
            )

            if profile is None:

                profile = profile_dataset(
                    df,
                    active_rules
                )

            quality_chart(profile)

            st.caption(
                "Counts describe the original dataset. "
                "Issue categories may overlap."
            )

        with right:

            st.subheader(
                "Agent mission control"
            )

            mission_control(run)

    else:

        st.info(
            "Load a CSV dataset to get started."
        )

    st.divider()

    st.subheader(
        "Investigation statistics"
    )

    if PUBLIC_DEMO:

        st.caption(
            "Statistics for this browser session."
        )

    try:

        stats = get_statistics()

        statistics_metrics(stats)

        recent = get_recent_investigations(
            limit=5
        )

        st.subheader(
            "Recent investigations"
        )

        if recent:

            history_df = pd.DataFrame(recent)

            columns = [
                "dataset_name",
                "mode",
                "status",
                "attempts",
                "created_at"
            ]

            st.dataframe(
                history_df[columns],

                use_container_width=True,

                hide_index=True
            )

        else:

            st.info(
                "No investigations recorded yet."
            )

    except Exception:

        st.warning(
            "Investigation history is unavailable."
        )


# ==========================================
# 20. DATASET WORKSPACE
# ==========================================

elif page == "Datasets":

    page_header(
        "Dataset Workspace",
        "Upload, inspect and configure your CSV dataset."
    )

    if run:

        st.info(
            "An investigation is already available. "
            "Finish or reject a pending plan before "
            "starting another investigation."
        )

        st.text(
            f"Current dataset: {run['dataset_name']}"
        )

        dataset_metrics(
            run["original_df"]
        )

        st.dataframe(
            run["original_df"].head(100),

            use_container_width=True,

            hide_index=True
        )

        if st.button(
            "Open Investigation",

            type="primary"
        ):

            go_to("AI Investigation")

        if not is_pending(run):

            if st.button(
                "Start New Investigation"
            ):

                new_investigation()

    else:

        st.subheader(
            "Dataset source"
        )

        left, right = st.columns(
            [2, 1]
        )

        with left:

            if PUBLIC_DEMO:

                uploaded = None

                st.file_uploader(
                    "Upload a CSV dataset",

                    type=["csv"],

                    disabled=True,

                    help=(
                        "Custom uploads are available "
                        "in the local application."
                    )
                )

                st.caption(
                    "Public demo uses synthetic data only."
                )

            else:

                uploaded = st.file_uploader(
                    "Upload a CSV dataset",

                    type=["csv"],

                    help="Maximum file size: 10 MB"
                )

            if uploaded is not None:

                if st.button(
                    "Load Uploaded Dataset",

                    type="primary",

                    icon=":material/upload:"
                ):

                    try:

                        load_draft(
                            uploaded.getvalue(),
                            uploaded.name
                        )

                        st.success(
                            "Dataset loaded successfully."
                        )

                    except Exception:

                        st.error(
                            "Unable to load the dataset. "
                            "Check its format and size."
                        )

        with right:

            st.markdown(
                "**Try a sample dataset**"
            )

            st.caption(
                "Explore DataFix AI using the "
                "included synthetic dataset."
            )

            if st.button(
                "Load Sample Dataset",

                use_container_width=True,

                icon=":material/description:"
            ):

                try:

                    load_sample()

                    st.success(
                        "Sample dataset loaded."
                    )

                except Exception:

                    st.error(
                        "Sample dataset could not be loaded."
                    )

        draft = st.session_state.df_draft

        if draft:

            st.divider()

            st.subheader(
                "Selected dataset"
            )

            st.text(
                draft["name"]
            )

            df = draft["df"]

            dataset_metrics(df)

            st.subheader(
                "Dataset preview"
            )

            st.caption(
                "Showing the first 100 records."
            )

            st.dataframe(
                df.head(100),

                use_container_width=True,

                hide_index=True,

                height=310
            )

            st.divider()

            configure_rules(draft)

            st.divider()

            if (
                not PUBLIC_DEMO
                and st.session_state.df_mode == "online"
            ):

                st.warning(
                    "Online planning sends profile "
                    "information to Gemini, potentially "
                    "including text values. Use "
                    "non-sensitive demo data only."
                )

                online_confirmed = st.checkbox(
                    "I confirm this dataset is suitable "
                    "for external AI processing.",

                    key=f"consent_{draft['key']}"
                )

            else:

                online_confirmed = True

            if st.button(
                "Start Data Quality Investigation",

                type="primary",

                icon=":material/play_arrow:",

                use_container_width=True,

                disabled=not online_confirmed
            ):

                with st.spinner(
                    "Profiling dataset and generating repair plan..."
                ):

                    start_workflow()

                go_to("AI Investigation")


# ==========================================
# 21. AI AGENT MISSION CONTROL
# ==========================================

elif page == "AI Investigation":

    page_header(
        "AI Agent Mission Control",
        "Inspect agent status, planning attempts and execution events."
    )

    if run is None:

        st.info(
            "Start an investigation to view agent activity."
        )

        mission_control(None)

        if st.button(
            "Configure Dataset",

            type="primary"
        ):

            go_to("Datasets")

    else:

        result = run["result"]

        st.caption(
            f"Investigation ID: {run['run_id']}"
        )

        st.text(
            f"Dataset: {run['dataset_name']}"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Requested mode",

            run["mode"].upper()
        )

        c2.metric(
            "Planning attempts",

            result.get("attempts", 0)
        )

        c3.metric(
            "Human approvals",

            sum(
                item["approved"]
                for item in run["approvals"]
            )
        )

        st.write(
            "**Status:**",

            status_label(get_status(run))
        )

        st.write(
            "**Actual planner:**",

            planner_source(run)
        )

        left, right = st.columns(
            [1, 1.2]
        )

        with left:

            st.subheader(
                "Agent workflow"
            )

            mission_control(run)

        with right:

            st.subheader(
                "Execution events"
            )

            logs = "\n".join(
                run["events"]
            )

            st.html(f"""
                <div class="df-terminal">
                    {escape(logs)}
                </div>
            """)

            st.caption(
                "Events are recorded at workflow boundaries. "
                "They are not live internal agent streams."
            )

            st.subheader(
                "Model attempt history"
            )

            model_rows = []

            for item in run["plan_history"]:

                for model in item["plan"].get(
                    "model_history", []
                ):

                    model_rows.append({
                        "planning_attempt": item["attempt"],
                        **model
                    })

            if model_rows:

                st.dataframe(
                    pd.DataFrame(model_rows),

                    use_container_width=True,

                    hide_index=True
                )

            elif PUBLIC_DEMO:

                st.caption(
                    "Public demo uses offline planning. "
                    "No external AI calls are made."
                )

            else:

                st.caption(
                    "No model attempt details available."
                )

        if result.get("profile"):

            with st.expander(
                "Dataset quality profile"
            ):

                st.json(
                    result["profile"]
                )

        with st.expander(
            "Authorized quality rules"
        ):

            st.json(
                run["rules"]
            )

        if is_pending(run):

            st.warning(
                "Human decision required before repair."
            )

            if st.button(
                "Review Repair Plan",

                type="primary",

                icon=":material/rule:",

                use_container_width=True
            ):

                go_to("Repair Center")

        elif get_status(run) == "completed":

            if st.button(
                "Open Verification Report",

                type="primary",

                icon=":material/verified_user:",

                use_container_width=True
            ):

                go_to("Verification")

        else:

            if get_status(run) == "cancelled":

                st.warning(
                    "Investigation was cancelled."
                )

            else:

                st.error(
                    "Investigation requires manual review "
                    "or could not be completed."
                )

                if result.get("error"):

                    st.text(
                        result["error"]
                    )

                if result.get("feedback"):

                    with st.expander(
                        "Workflow feedback"
                    ):

                        st.json(
                            result["feedback"]
                        )

        if not is_pending(run):

            if st.button(
                "New Investigation"
            ):

                new_investigation()


# ==========================================
# 22. REPAIR CENTER
# ==========================================

elif page == "Repair Center":

    page_header(
        "Repair Center",
        "Review and authorize proposed data transformations."
    )

    if run is None:

        st.info(
            "No repair plan available."
        )

        if st.button(
            "Configure Dataset"
        ):

            go_to("Datasets")

    else:

        plan = get_plan(run)

        if plan:

            actions = plan.get(
                "actions", []
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Repair operations",

                len(actions)
            )

            c2.metric(
                "High priority",

                sum(
                    action.get("priority") == "high"
                    for action in actions
                )
            )

            c3.metric(
                "Unresolved issues",

                len(
                    plan.get("unresolved_issues", [])
                )
            )

            st.subheader(
                "Proposed repair plan"
            )

            st.text(
                plan.get("summary", "")
            )

            st.caption(
                f"Planner source: {planner_source(run)}"
            )

            if actions:

                st.dataframe(
                    pd.DataFrame(actions),

                    use_container_width=True,

                    hide_index=True
                )

            else:

                st.info(
                    "No repair operations were proposed."
                )

            unresolved = plan.get(
                "unresolved_issues", []
            )

            if unresolved:

                st.subheader(
                    "Issues for manual review"
                )

                for issue in unresolved:

                    st.text(
                        f"• {issue}"
                    )

            with st.expander(
                "Full structured repair plan"
            ):

                st.json(plan)

        else:

            st.info(
                "No repair plan is available."
            )

        if run["approvals"]:

            with st.expander(
                "Approval history"
            ):

                approval_rows = [
                    {
                        "attempt": item["attempt"],

                        "approved": item["approved"],

                        "timestamp": item["timestamp"]
                    }
                    for item in run["approvals"]
                ]

                st.dataframe(
                    pd.DataFrame(approval_rows),

                    use_container_width=True,

                    hide_index=True
                )

        if is_pending(run):

            st.warning(
                "No repair will be performed without "
                "your explicit authorization."
            )

            col1, col2 = st.columns(2)

            with col1:

                if st.button(
                    "Approve & Execute Repair",

                    type="primary",

                    icon=":material/check_circle:",

                    use_container_width=True
                ):

                    with st.spinner(
                        "Executing repairs and verification..."
                    ):

                        resume_workflow(True)

                    if is_pending(run):

                        go_to("Repair Center")

                    elif get_status(run) == "completed":

                        go_to("Verification")

                    else:

                        go_to("AI Investigation")

            with col2:

                if st.button(
                    "Reject Repair Plan",

                    icon=":material/cancel:",

                    use_container_width=True
                ):

                    with st.spinner(
                        "Cancelling investigation..."
                    ):

                        resume_workflow(False)

                    go_to("AI Investigation")

        elif get_status(run) == "completed":

            st.success(
                "The approved repair plan was executed."
            )

            if st.button(
                "View Verification Report"
            ):

                go_to("Verification")

        else:

            st.info(
                "This investigation is not awaiting approval."
            )


# ==========================================
# 23. VERIFICATION REPORTS
# ==========================================

elif page == "Verification":

    page_header(
        "Verification Reports",
        "Compare original and repaired data with integrity checks."
    )

    if run is None:

        st.info(
            "No investigation report is available."
        )

    else:

        result = run["result"]

        report = result.get(
            "verification", {}
        )

        if not report:

            st.info(
                "Complete an approved repair to "
                "generate a verification report."
            )

        elif not report.get("passed"):

            st.error(
                "Verification failed. CSV export is blocked."
            )

            for issue in report.get("issues", []):

                st.text(
                    f"• {issue}"
                )

            with st.expander(
                "Verification details"
            ):

                st.json(report)

        elif get_status(run) != "completed":

            st.warning(
                "Verification passed, but export "
                "has not completed successfully."
            )

            st.json(report)

        else:

            st.success(
                "Dataset successfully repaired and verified."
            )

            c1, c2, c3, c4 = st.columns(4)

            metrics = [
                (
                    c1,
                    "Cleaned records",
                    "rows_before",
                    "rows_after"
                ),

                (
                    c2,
                    "Duplicates",
                    "duplicates_before",
                    "duplicates_after"
                ),

                (
                    c3,
                    "Invalid numeric",
                    "invalid_numeric_before",
                    "invalid_numeric_after"
                ),

                (
                    c4,
                    "Negative values",
                    "negative_values_before",
                    "negative_values_after"
                )
            ]

            for col, label, before_key, after_key in metrics:

                before = report.get(
                    before_key, 0
                )

                after = report.get(
                    after_key, 0
                )

                col.metric(
                    label,

                    after,

                    delta=after - before,

                    delta_color="off"
                )

            st.subheader(
                "Before vs. after"
            )

            comparison_chart(report)

            st.info(
                "Missing values may increase when invalid "
                "values become missing data. "
                "Unknown information is not invented."
            )

            left, right = st.columns(2)

            with left:

                st.subheader(
                    "Remaining missing values"
                )

                missing = {
                    column: count

                    for column, count in report.get(
                        "remaining_missing_values", {}
                    ).items()

                    if count > 0
                }

                if missing:

                    st.dataframe(
                        pd.DataFrame(
                            list(missing.items()),

                            columns=[
                                "Column",
                                "Count"
                            ]
                        ),

                        hide_index=True,

                        use_container_width=True
                    )

                else:

                    st.success(
                        "No missing values detected."
                    )

            with right:

                st.subheader(
                    "Potential outliers"
                )

                outliers = {
                    column: count

                    for column, count in report.get(
                        "remaining_outliers", {}
                    ).items()

                    if count > 0
                }

                if outliers:

                    st.dataframe(
                        pd.DataFrame(
                            list(outliers.items()),

                            columns=[
                                "Column",
                                "Count"
                            ]
                        ),

                        hide_index=True,

                        use_container_width=True
                    )

                else:

                    st.success(
                        "No outliers detected in configured "
                        "numeric columns."
                    )

            st.divider()

            try:

                if PUBLIC_DEMO:

                    csv_bytes = run.get(
                        "csv_bytes"
                    )

                    if csv_bytes is None:

                        raise OSError(
                            "CSV export unavailable."
                        )

                else:

                    csv_bytes = (
                        run["output_path"].read_bytes()
                    )

                cleaned_df = pd.read_csv(
                    BytesIO(csv_bytes),

                    dtype="string",

                    keep_default_na=False,

                    na_values=[""]
                )

                st.subheader(
                    "Dataset comparison"
                )

                tab1, tab2 = st.tabs([
                    "Original dataset",
                    "Cleaned dataset"
                ])

                with tab1:

                    st.dataframe(
                        run["original_df"].head(100),

                        use_container_width=True,

                        hide_index=True,

                        height=340
                    )

                with tab2:

                    st.dataframe(
                        cleaned_df.head(100),

                        use_container_width=True,

                        hide_index=True,

                        height=340
                    )

                st.caption(
                    "Downloaded CSV includes all records."
                )

                st.download_button(
                    "Download Cleaned CSV",

                    data=csv_bytes,

                    file_name="cleaned_dataset.csv",

                    mime="text/csv",

                    type="primary",

                    icon=":material/download:",

                    use_container_width=True
                )

                st.caption(
                    "Treat untrusted CSV content carefully "
                    "when opening it in spreadsheet software."
                )

            except Exception:

                st.error(
                    "Unable to read the cleaned CSV."
                )

            if result.get("execution_history"):

                st.subheader(
                    "Executed repair operations"
                )

                st.dataframe(
                    pd.DataFrame(
                        result["execution_history"]
                    ),

                    use_container_width=True,

                    hide_index=True
                )

            with st.expander(
                "Complete verification report"
            ):

                st.json(report)

            if st.button(
                "Start New Investigation"
            ):

                new_investigation()


# ==========================================
# 24. INVESTIGATION HISTORY
# ==========================================

elif page == "History":

    page_header(
        "Investigation History",
        "Review previous data repairs and recorded outcomes."
    )

    if PUBLIC_DEMO:

        st.info(
            "Public demo history is private to this "
            "session and is not permanently stored. "
            "The most recent 20 investigations are retained."
        )

    try:

        stats = get_statistics()

        statistics_metrics(stats)

        history = get_recent_investigations(
            limit=100
        )

        if history:

            history_df = pd.DataFrame(history)

            search = st.text_input(
                "Search by dataset name"
            )

            statuses = sorted(
                history_df["status"].unique().tolist()
            )

            selected_status = st.selectbox(
                "Filter by status",

                ["All"] + statuses
            )

            filtered = history_df.copy()

            if search:

                filtered = filtered[
                    filtered["dataset_name"].str.contains(
                        search,

                        case=False,

                        regex=False,

                        na=False
                    )
                ]

            if selected_status != "All":

                filtered = filtered[
                    filtered["status"] == selected_status
                ]

            st.subheader(
                "Investigation records"
            )

            visible_columns = [
                "dataset_name",
                "mode",
                "status",
                "attempts",
                "duration_seconds",
                "created_at"
            ]

            st.dataframe(
                filtered[visible_columns],

                hide_index=True,

                use_container_width=True
            )

            if not filtered.empty:

                names = dict(
                    zip(
                        filtered["run_id"],

                        filtered["dataset_name"]
                    )
                )

                selected_run = st.selectbox(
                    "Inspect investigation",

                    options=filtered["run_id"].tolist(),

                    format_func=lambda rid: (
                        f"{names[rid]} · {rid[:8]}"
                    )
                )

                investigation = get_investigation(
                    selected_run
                )

                if investigation:

                    st.subheader(
                        "Investigation details"
                    )

                    tabs = st.tabs([
                        "Repair plan",
                        "Verification",
                        "Approvals",
                        "Full record"
                    ])

                    with tabs[0]:

                        st.json(
                            investigation.get(
                                "repair_plan", {}
                            )
                        )

                    with tabs[1]:

                        st.json(
                            investigation.get(
                                "verification", {}
                            )
                        )

                    with tabs[2]:

                        st.json(
                            investigation.get(
                                "approvals", []
                            )
                        )

                    with tabs[3]:

                        st.json(
                            investigation
                        )

            else:

                st.info(
                    "No investigations match the filters."
                )

        else:

            st.info(
                "No previous investigations recorded."
            )

    except Exception:

        st.error(
            "Unable to retrieve investigation history."
        )


# ==========================================
# 25. WORKSPACE SETTINGS
# ==========================================

elif page == "Settings":

    page_header(
        "Workspace Settings",
        "Configure investigation behavior and inspect AI settings."
    )

    st.subheader(
        "Workflow preferences"
    )

    st.write(
        "**Operating mode:**",

        st.session_state.df_mode.upper()
    )

    if PUBLIC_DEMO:

        st.caption(
            "Public demo uses offline planning only."
        )

        st.slider(
            "Maximum planning attempts",

            min_value=1,

            max_value=3,

            value=1,

            disabled=True
        )

    else:

        st.caption(
            "Change the operating mode from the sidebar."
        )

        st.session_state.df_max_attempts = st.slider(
            "Maximum planning attempts",

            min_value=1,

            max_value=3,

            value=st.session_state.df_max_attempts,

            help="Applies to the next investigation."
        )

    st.divider()

    st.subheader(
        "Gemini configuration"
    )

    if PUBLIC_DEMO:

        agent_card(
            "Gemini AI",

            "Available in the full local application.",

            "DISABLED"
        )

        st.caption(
            "Public demo does not require API credentials."
        )

        st.write(
            "**Planner:** Offline rule-based planning"
        )

    else:

        try:

            candidates = get_model_candidates()

            for index, model in enumerate(candidates):

                agent_card(
                    "Primary model"
                    if index == 0
                    else f"Fallback model {index}",

                    model,

                    "CONFIGURED"
                )

        except Exception:

            st.warning(
                "No Gemini model configuration available."
            )

        st.write(
            "**Automatic offline fallback:**",

            "Enabled"
            if allow_offline_fallback()
            else "Disabled"
        )

        st.caption(
            "Configured models are not necessarily available. "
            "Edit .env to change configuration and "
            "restart the Streamlit server."
        )

    st.divider()

    st.subheader(
        "Storage and privacy"
    )

    if PUBLIC_DEMO:

        st.write(
            "Database: Session memory"
        )

        st.write(
            "Storage: Temporary files and session CSV bytes"
        )

        st.write(
            "Checkpointing: In-memory LangGraph state"
        )

        st.write(
            "Dataset source: Synthetic sample only"
        )

        st.success(
            "No API credentials or private dataset "
            "uploads are required."
        )

        if st.button(
            "Clear Session History",

            icon=":material/delete:"
        ):

            st.session_state.demo_history = []

            st.rerun()

    else:

        st.write(
            "Database: SQLite"
        )

        st.write(
            "Storage: Local filesystem"
        )

        st.write(
            "Checkpointing: In-memory LangGraph state"
        )

        st.warning(
            "This workspace is intended for local, "
            "single-user development. Do not expose it "
            "publicly with private datasets."
        )

    st.divider()

    st.subheader(
        "About DataFix AI"
    )

    brand_block(
        "VERSION 1.0"
    )

    st.write(
        "An independently developed agentic data "
        "quality investigation and repair system."
    )

    st.caption(
        "Individual Project · Investigate · Repair · Verify"
    )

    st.subheader(
        "Technology stack"
    )

    technologies = [
        "Python",
        "Pandas",
        "Google Gemini",
        "LangChain",
        "LangGraph",
        "SQLite",
        "Streamlit",
        "Plotly"
    ]

    columns = st.columns(4)

    for index, technology in enumerate(technologies):

        with columns[index % 4]:

            with st.container(border=True):

                st.write(
                    f"**{technology}**"
                )

    if PUBLIC_DEMO:

        st.caption(
            "Gemini and SQLite are features of the "
            "full local application."
        )

    st.link_button(
        "View GitHub Repository",

        "https://github.com/harshadahire77/DataFix-AI",

        icon=":material/code:",

        use_container_width=True
    )


# ==========================================
# 26. GLOBAL STATUS
# ==========================================

if run and run.get("memory_error"):

    st.warning(
        "The investigation history could not be saved."
    )

    if not is_pending(run):

        if st.button(
            "Retry Saving Investigation",

            key="retry_memory_save"
        ):

            finalize_run(run)

            st.rerun()


# ==========================================
# 27. FOOTER
# ==========================================

footer()