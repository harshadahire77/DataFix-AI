from uuid import uuid4

import pandas as pd

from langgraph.types import Command

import workflow.graph as graph_module

from agents.offline_planner import offline_planner


def sample_dataset():

    return pd.DataFrame({
        "id": [1, 2, 1, 3],
        "age": ["25", "-5", "25", "unknown"],
        "city": ["Pune", "MUMBAI", "Pune", "delhi"]
    })


def sample_rules():

    return {
        "age": {
            "numeric": True,
            "non_negative": True,
            "allow_imputation": False
        },
        "city": {
            "normalize_text": True
        }
    }


def initial_state(mode="offline"):

    return {
        "mode": mode,
        "rules": sample_rules(),
        "attempts": 0,
        "max_attempts": 3,
        "approved": False,
        "status": "started"
    }


def graph_config():

    return {
        "configurable": {
            "thread_id": uuid4().hex
        }
    }


# ==========================================
# Test Successful Workflow
# ==========================================

def test_successful_workflow(tmp_path):

    df = sample_dataset()

    output = tmp_path / "cleaned.csv"

    graph = graph_module.build_graph(
        df,
        output
    )

    config = graph_config()

    result = graph.invoke(
        initial_state(),
        config=config
    )

    assert result.get("__interrupt__")

    assert not output.exists()

    result = graph.invoke(
        Command(resume=True),
        config=config
    )

    assert result["status"] == "completed"

    assert result["verification"]["passed"]

    assert output.exists()

    cleaned = pd.read_csv(output)

    assert len(cleaned) == 3

    assert len(df) == 4


# ==========================================
# Test Human Rejection
# ==========================================

def test_rejected_workflow(tmp_path):

    output = tmp_path / "rejected.csv"

    graph = graph_module.build_graph(
        sample_dataset(),
        output
    )

    config = graph_config()

    result = graph.invoke(
        initial_state(),
        config=config
    )

    assert result.get("__interrupt__")

    result = graph.invoke(
        Command(resume=False),
        config=config
    )

    assert result["status"] == "cancelled"

    assert not output.exists()


# ==========================================
# Test Autonomous Replanning
# ==========================================

def test_autonomous_replanning(
    tmp_path,
    monkeypatch
):

    calls = []

    def fake_planner(
        profile,
        rules,
        feedback=None
    ):

        calls.append(feedback)

        if len(calls) == 1:

            # Intentionally incomplete plan
            return {
                "summary": "Incomplete test plan",
                "actions": [],
                "unresolved_issues": [],
                "planner_source": "gemini"
            }

        # Generate a corrected test plan
        plan = offline_planner(profile, rules)

        plan["planner_source"] = "gemini"

        return plan

    monkeypatch.setattr(
        graph_module,
        "planner_agent",
        fake_planner
    )

    output = tmp_path / "replanned.csv"

    graph = graph_module.build_graph(
        sample_dataset(),
        output
    )

    config = graph_config()

    result = graph.invoke(
        initial_state("online"),
        config=config
    )

    assert result.get("__interrupt__")

    # Approve first incomplete plan

    result = graph.invoke(
        Command(resume=True),
        config=config
    )

    # Verification should trigger replanning

    assert result.get("__interrupt__")

    assert result["attempts"] == 2

    assert calls[1] is not None

    assert calls[1]["issues"]

    assert not output.exists()

    # Approve the corrected plan

    result = graph.invoke(
        Command(resume=True),
        config=config
    )

    assert result["status"] == "completed"

    assert result["verification"]["passed"]

    assert output.exists()

    assert len(calls) == 2


# ==========================================
# Test Maximum Retry Limit
# ==========================================

def test_maximum_retry_limit(
    tmp_path,
    monkeypatch
):

    def fake_planner(
        profile,
        rules,
        feedback=None
    ):

        return {
            "summary": "Incomplete test plan",
            "actions": [],
            "unresolved_issues": [],
            "planner_source": "gemini"
        }

    monkeypatch.setattr(
        graph_module,
        "planner_agent",
        fake_planner
    )

    output = tmp_path / "failed.csv"

    graph = graph_module.build_graph(
        sample_dataset(),
        output
    )

    config = graph_config()

    result = graph.invoke(
        initial_state("online"),
        config=config
    )

    for _ in range(3):

        assert result.get("__interrupt__")

        result = graph.invoke(
            Command(resume=True),
            config=config
        )

    assert result["status"] == "manual_review"

    assert result["attempts"] == 3

    assert not result.get("__interrupt__")

    assert not output.exists()


# ==========================================
# Test Planning API Failure
# ==========================================

def test_planning_failure(
    tmp_path,
    monkeypatch
):

    def fake_planner(*args, **kwargs):

        raise RuntimeError("503 UNAVAILABLE")

    monkeypatch.setattr(
        graph_module,
        "planner_agent",
        fake_planner
    )

    output = tmp_path / "api_failure.csv"

    graph = graph_module.build_graph(
        sample_dataset(),
        output
    )

    result = graph.invoke(
        initial_state("online"),
        config=graph_config()
    )

    assert result["status"] == "planning_error"

    assert not output.exists()


# ==========================================
# Test Offline Fallback Workflow
# ==========================================

def test_offline_fallback_workflow(
    tmp_path,
    monkeypatch
):

    def fake_planner(
        profile,
        rules,
        feedback=None
    ):

        plan = offline_planner(profile, rules)

        plan["planner_source"] = "offline_fallback"

        plan["model_used"] = None

        return plan

    monkeypatch.setattr(
        graph_module,
        "planner_agent",
        fake_planner
    )

    output = tmp_path / "fallback.csv"

    graph = graph_module.build_graph(
        sample_dataset(),
        output
    )

    config = graph_config()

    result = graph.invoke(
        initial_state("online"),
        config=config
    )

    assert result.get("__interrupt__")

    assert result["repair_plan"][
        "planner_source"
    ] == "offline_fallback"

    result = graph.invoke(
        Command(resume=True),
        config=config
    )

    assert result["status"] == "completed"

    assert output.exists()