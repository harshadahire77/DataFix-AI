from pathlib import Path

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt

from workflow.state import DataFixState

from agents.planner_agent import planner_agent
from agents.offline_planner import offline_planner
from agents.repair_agent import repair_agent
from agents.verifier_agent import verifier_agent

from tools.profiling_tools import profile_dataset
from tools.validation_tools import validate_plan


def build_graph(original_df, output_path):

    original_df = original_df.copy()

    cleaned_df = None

    # ==========================================
    # 1. Profiler Node
    # ==========================================

    def profiler_node(state: DataFixState):

        print("\n[Graph] Profiling dataset")

        profile = profile_dataset(
            original_df,
            state["rules"]
        )

        return {
            "profile": profile,
            "status": "profiled"
        }

    # ==========================================
    # 2. Planner Node
    # ==========================================

    def planner_node(state: DataFixState):

        attempts = state.get("attempts", 0) + 1

        print(
            f"\n[Graph] Planning attempt "
            f"{attempts}/{state['max_attempts']}"
        )

        try:

            if state["mode"] == "offline":

                plan = offline_planner(
                    state["profile"],
                    state["rules"]
                )

            else:

                plan = planner_agent(
                    state["profile"],
                    state["rules"],
                    state.get("feedback")
                )

        except Exception as error:

            return {
                "attempts": attempts,
                "approved": False,
                "status": "planning_error",
                "error": str(error)
            }

        try:

            validate_plan(
                original_df,
                plan,
                state["rules"]
            )

        except ValueError as error:

            return {
                "attempts": attempts,
                "repair_plan": plan,
                "approved": False,
                "status": "manual_review",
                "feedback": {
                    "error": str(error),
                    "previous_plan": plan
                }
            }

        return {
            "repair_plan": plan,
            "attempts": attempts,
            "approved": False,
            "error": "",
            "status": "plan_ready"
        }

    # ==========================================
    # 3. Human Approval Node
    # ==========================================

    def approval_node(state: DataFixState):

        approved = interrupt({
            "message": "Approve the proposed repair plan?",
            "mode": state["mode"],
            "plan": state["repair_plan"],
            "attempt": state["attempts"]
        })

        return {
            "approved": approved is True,
            "status": (
                "approved"
                if approved is True
                else "cancelled"
            )
        }

    # ==========================================
    # 4. Repair Node
    # ==========================================

    def repair_node(state: DataFixState):

        nonlocal cleaned_df

        cleaned_df = None

        try:

            cleaned_df, history = repair_agent(
                original_df,
                state["repair_plan"],
                state["rules"],
                approved=state["approved"]
            )

            return {
                "execution_history": history,
                "status": "repaired"
            }

        except Exception as error:

            return {
                "status": "manual_review",
                "feedback": {
                    "error": str(error),
                    "previous_plan": state["repair_plan"]
                }
            }

    # ==========================================
    # 5. Verification Node
    # ==========================================

    def verifier_node(state: DataFixState):

        try:

            verification = verifier_agent(
                original_df,
                cleaned_df,
                state["rules"],
                state["repair_plan"]
            )

            # Check that known repairable issues
            # have actually been resolved.

            if verification["passed"]:

                if verification["duplicates_after"] > 0:

                    verification["issues"].append(
                        "Duplicate records remain"
                    )

                if verification["invalid_numeric_after"] > 0:

                    verification["issues"].append(
                        "Invalid numeric values remain"
                    )

                if verification["negative_values_after"] > 0:

                    verification["issues"].append(
                        "Prohibited negative values remain"
                    )

                if any(
                    verification[
                        "remaining_inconsistent_text"
                    ].values()
                ):

                    verification["issues"].append(
                        "Inconsistent text values remain"
                    )

                verification["passed"] = (
                    len(verification["issues"]) == 0
                )

        except Exception as error:

            verification = {
                "passed": False,
                "issues": [str(error)]
            }

        if verification["passed"]:

            return {
                "verification": verification,
                "status": "verified"
            }

        return {
            "verification": verification,
            "status": "manual_review",
            "feedback": {
                "issues": verification["issues"],
                "previous_plan": state["repair_plan"]
            }
        }

    # ==========================================
    # 6. Export Node
    # ==========================================

    def export_node(state: DataFixState):

        path = Path(output_path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        cleaned_df.to_csv(
            path,
            index=False
        )

        print("\n[Graph] Cleaned CSV exported")

        return {
            "output_path": str(path),
            "status": "completed"
        }

    # ==========================================
    # 7. Conditional Routing
    # ==========================================

    def retry_or_stop(state):

        if (
            state["mode"] == "online"
            and state["attempts"] < state["max_attempts"]
        ):

            print("\n[Graph] Revising repair plan")

            return "plan"

        return "stop"

    def after_planning(state):

        if state["status"] == "planning_error":
            return "stop"

        if state["status"] == "plan_ready":
            return "approve"

        return retry_or_stop(state)

    def after_approval(state):

        if state["approved"]:
            return "repair"

        return "stop"

    def after_repair(state):

        if state["status"] == "repaired":
            return "verify"

        return retry_or_stop(state)

    def after_verification(state):

        if state["status"] == "verified":
            return "export"

        return retry_or_stop(state)

    # ==========================================
    # 8. Build LangGraph Workflow
    # ==========================================

    workflow = StateGraph(DataFixState)

    workflow.add_node("profiler", profiler_node)
    workflow.add_node("planner", planner_node)
    workflow.add_node("approval", approval_node)
    workflow.add_node("repair", repair_node)
    workflow.add_node("verifier", verifier_node)
    workflow.add_node("export", export_node)

    # Normal edges

    workflow.add_edge(START, "profiler")

    workflow.add_edge("profiler", "planner")

    # Conditional edges

    workflow.add_conditional_edges(
        "planner",
        after_planning,
        {
            "approve": "approval",
            "plan": "planner",
            "stop": END
        }
    )

    workflow.add_conditional_edges(
        "approval",
        after_approval,
        {
            "repair": "repair",
            "stop": END
        }
    )

    workflow.add_conditional_edges(
        "repair",
        after_repair,
        {
            "verify": "verifier",
            "plan": "planner",
            "stop": END
        }
    )

    workflow.add_conditional_edges(
        "verifier",
        after_verification,
        {
            "export": "export",
            "plan": "planner",
            "stop": END
        }
    )

    workflow.add_edge("export", END)

    # Enable human-in-the-loop checkpointing

    memory = InMemorySaver()

    return workflow.compile(
        checkpointer=memory
    )