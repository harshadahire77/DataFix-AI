from typing import TypedDict


class DataFixState(TypedDict, total=False):

    # Configuration
    mode: str
    rules: dict
    max_attempts: int

    # Dataset analysis
    profile: dict

    # Repair planning
    repair_plan: dict
    attempts: int
    feedback: dict

    # Human approval
    approved: bool

    # Repair execution
    execution_history: list

    # Verification
    verification: dict

    # Final results
    status: str
    error: str
    output_path: str