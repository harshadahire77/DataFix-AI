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


# ==========================================
# Build DataFix AI Workflow
# ==========================================

def build_graph(original_df, output_path):

    original_df = original_df.copy()

    cleaned_df = None

    # ==========================================
    # 1. Profiler Node
    # ==========================================

    def profiler_node(state):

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

    def planner_node(state):

        attempts = state.get("attempts", 0) + 1

        print(
            f"\n[Graph] Planning attempt "
            f"{attempts}/{state['max_attempts']}"
        )

        try:

            # Offline deterministic planning

            if state["mode"] == "offline":

                plan = offline_planner(
                    state["profile"],
                    state["rules"]
                )

                plan["planner_source"] = "offline"
                plan["model_used"] = None

            # Online AI planning with model fallback

            else:

                plan = planner_agent(
                    state["profile"],
                    state["rules"],
                    state.get("feedback")
                )

        except Exception as error:

            print(
                "[Graph] Planning failed:",
                type(error).__name__
            )

            return {
                "attempts": attempts,
                "approved": False,
                "repair_plan": {},
                "execution_history": [],
                "verification": {},
                "status": "planning_error",
                "error": type(error).__name__
            }

        # Validate proposed repair plan

        try:

            validate_plan(
                original_df,
                plan,
                state["rules"]
            )

        except ValueError as error:

            print(
                "[Graph] Repair plan rejected:",
                str(error)
            )

            return {
                "attempts": attempts,
                "repair_plan": plan,
                "approved": False,
                "execution_history": [],
                "verification": {},
                "status": "manual_review",
                "feedback": {
                    "error": str(error),
                    "previous_plan": plan
                }
            }

        print("[Graph] Repair plan validated")

        return {
            "repair_plan": plan,
            "attempts": attempts,
            "approved": False,
            "execution_history": [],
            "verification": {},
            "error": "",
            "status": "plan_ready"
        }

    # ==========================================
    # 3. Human Approval Node
    # ==========================================

    def approval_node(state):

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

    def repair_node(state):

        nonlocal cleaned_df

        cleaned_df = None

        try:

            # Every repair attempt starts from
            # the original dataset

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

            print(
                "[Graph] Repair execution failed:",
                type(error).__name__
            )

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

    def verifier_node(state):

        try:

            if cleaned_df is None:

                raise ValueError(
                    "No repaired dataset available"
                )

            verification = verifier_agent(
                original_df,
                cleaned_df,
                state["rules"],
                state["repair_plan"]
            )

            if verification["passed"]:

                # Check remaining duplicate records

                if verification["duplicates_after"] > 0:

                    verification["issues"].append(
                        "Duplicate records remain"
                    )

                # Check remaining invalid numeric values

                if verification["invalid_numeric_after"] > 0:

                    verification["issues"].append(
                        "Invalid numeric values remain"
                    )

                # Check remaining prohibited negative values

                if verification["negative_values_after"] > 0:

                    verification["issues"].append(
                        "Prohibited negative values remain"
                    )

                # Check numeric column types

                if any(
                    verification.get(
                        "remaining_numeric_type_mismatch",
                        {}
                    ).values()
                ):

                    verification["issues"].append(
                        "Numeric column type mismatch remains"
                    )

                # Check inconsistent text and formatting

                if (
                    any(
                        verification.get(
                            "remaining_inconsistent_text",
                            {}
                        ).values()
                    )
                    or any(
                        verification.get(
                            "remaining_text_format_changes",
                            {}
                        ).values()
                    )
                ):

                    verification["issues"].append(
                        "Text formatting issues remain"
                    )

                # Determine final verification status

                verification["passed"] = (
                    len(verification["issues"]) == 0
                )

        except Exception as error:

            verification = {
                "passed": False,
                "issues": [
                    f"Verification error: "
                    f"{type(error).__name__}"
                ]
            }

        # Successful verification

        if verification["passed"]:

            print("[Graph] Verification successful")

            return {
                "verification": verification,
                "status": "verified",
                "feedback": {}
            }

        # Failed verification

        print("[Graph] Verification failed")

        for issue in verification["issues"]:

            print(f"[Graph] Issue: {issue}")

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

    def export_node(state):

        if not state.get("approved", False):

            return {
                "status": "workflow_error",
                "error": "Repair was not approved"
            }

        if not state.get(
            "verification", {}
        ).get("passed", False):

            return {
                "status": "workflow_error",
                "error": "Dataset has not passed verification"
            }

        if cleaned_df is None:

            return {
                "status": "workflow_error",
                "error": "No cleaned dataset available"
            }

        try:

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
                "status": "completed",
                "error": ""
            }

        except Exception as error:

            print(
                "[Graph] CSV export failed:",
                type(error).__name__
            )

            return {
                "status": "workflow_error",
                "error": type(error).__name__
            }

    # ==========================================
    # 7. Retry and Recovery Logic
    # ==========================================

    def retry_or_stop(state):

        plan = state.get("repair_plan", {})

        # Do not repeat a deterministic fallback plan

        if plan.get("planner_source") == "offline_fallback":

            print(
                "[Graph] Offline fallback requires "
                "manual review"
            )

            return "stop"

        # Offline mode cannot perform AI replanning

        if state["mode"] == "offline":

            print(
                "[Graph] Offline workflow requires "
                "manual review"
            )

            return "stop"

        # Online autonomous replanning

        if (
            state["mode"] == "online"
            and state["attempts"] < state["max_attempts"]
        ):

            print(
                "\n[Graph] Revising repair plan "
                "using previous feedback"
            )

            return "plan"

        # Maximum attempts reached

        print(
            "[Graph] Maximum planning attempts reached"
        )

        return "stop"

    # ==========================================
    # 8. Conditional Routing
    # ==========================================

    def after_planning(state):

        if state["status"] == "planning_error":

            return "stop"

        if state["status"] == "plan_ready":

            return "approve"

        return retry_or_stop(state)


    def after_approval(state):

        if state.get("approved", False):

            return "repair"

        print("[Graph] Repair rejected by user")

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
    # 9. Initialize LangGraph StateGraph
    # ==========================================

    workflow = StateGraph(DataFixState)

    # Register nodes

    workflow.add_node(
        "profiler",
        profiler_node
    )

    workflow.add_node(
        "planner",
        planner_node
    )

    workflow.add_node(
        "approval",
        approval_node
    )

    workflow.add_node(
        "repair",
        repair_node
    )

    workflow.add_node(
        "verifier",
        verifier_node
    )

    workflow.add_node(
        "export",
        export_node
    )

    # ==========================================
    # 10. Normal Edges
    # ==========================================

    workflow.add_edge(
        START,
        "profiler"
    )

    workflow.add_edge(
        "profiler",
        "planner"
    )

    # ==========================================
    # 11. Conditional Edges
    # ==========================================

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

    workflow.add_edge(
        "export",
        END
    )

    # ==========================================
    # 12. Compile Workflow With Checkpointing
    # ==========================================

    memory = InMemorySaver()

    graph = workflow.compile(
        checkpointer=memory
    )

    return graph