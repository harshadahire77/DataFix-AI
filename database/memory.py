import json
import sqlite3

from pathlib import Path
from datetime import datetime, timezone
from contextlib import closing


DB_PATH = Path(__file__).resolve().parent / "datafix.db"


# ==========================================
# Initialize Database
# ==========================================

def initialize_database(db_path=DB_PATH):

    db_path = Path(db_path)

    db_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with closing(sqlite3.connect(db_path)) as conn:

        with conn:

            conn.execute("""
                CREATE TABLE IF NOT EXISTS investigations (
                    run_id TEXT PRIMARY KEY,
                    dataset_name TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    duration_seconds REAL,
                    attempts INTEGER,
                    profile TEXT,
                    repair_plan TEXT,
                    approvals TEXT,
                    execution_history TEXT,
                    verification TEXT,
                    output_path TEXT
                )
            """)


# ==========================================
# Save Investigation
# ==========================================

def save_investigation(
    run_id,
    dataset_name,
    mode,
    result,
    approvals,
    duration_seconds,
    db_path=DB_PATH
):

    initialize_database(db_path)

    created_at = datetime.now(
        timezone.utc
    ).isoformat()

    with closing(sqlite3.connect(db_path)) as conn:

        with conn:

            conn.execute("""
                INSERT INTO investigations (
                    run_id,
                    dataset_name,
                    mode,
                    status,
                    created_at,
                    duration_seconds,
                    attempts,
                    profile,
                    repair_plan,
                    approvals,
                    execution_history,
                    verification,
                    output_path
                )

                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                run_id,
                dataset_name,
                mode,
                result.get("status", "unknown"),
                created_at,
                duration_seconds,
                result.get("attempts", 0),
                json.dumps(result.get("profile", {})),
                json.dumps(result.get("repair_plan", {})),
                json.dumps(approvals),
                json.dumps(
                    result.get("execution_history", [])
                ),
                json.dumps(
                    result.get("verification", {})
                ),
                result.get("output_path")
            ))

    print("\n[Memory] Investigation saved successfully")


# ==========================================
# Retrieve Investigation History
# ==========================================

def get_recent_investigations(
    limit=10,
    db_path=DB_PATH
):

    initialize_database(db_path)

    with closing(sqlite3.connect(db_path)) as conn:

        conn.row_factory = sqlite3.Row

        cursor = conn.execute("""
            SELECT
                run_id,
                dataset_name,
                mode,
                status,
                created_at,
                duration_seconds,
                attempts,
                output_path
            FROM investigations
            ORDER BY created_at DESC
            LIMIT ?
        """, (limit,))

        return [
            dict(row)
            for row in cursor.fetchall()
        ]


# ==========================================
# Retrieve a Specific Investigation
# ==========================================

def get_investigation(run_id, db_path=DB_PATH):

    initialize_database(db_path)

    with closing(sqlite3.connect(db_path)) as conn:

        conn.row_factory = sqlite3.Row

        cursor = conn.execute("""
            SELECT *
            FROM investigations
            WHERE run_id = ?
        """, (run_id,))

        row = cursor.fetchone()

        if row is None:
            return None

        result = dict(row)

        json_fields = [
            "profile",
            "repair_plan",
            "approvals",
            "execution_history",
            "verification"
        ]

        for field in json_fields:

            if result[field]:

                result[field] = json.loads(
                    result[field]
                )

        return result


# ==========================================
# Overall Investigation Statistics
# ==========================================

def get_statistics(db_path=DB_PATH):

    initialize_database(db_path)

    with closing(sqlite3.connect(db_path)) as conn:

        conn.row_factory = sqlite3.Row

        cursor = conn.execute("""
            SELECT
                COUNT(*) AS total_runs,

                COALESCE(SUM(
                    CASE WHEN status = 'completed'
                    THEN 1 ELSE 0 END
                ), 0) AS successful_runs,

                COALESCE(SUM(
                    CASE WHEN status = 'cancelled'
                    THEN 1 ELSE 0 END
                ), 0) AS cancelled_runs,

                COALESCE(SUM(
                    CASE WHEN status NOT IN (
                        'completed', 'cancelled'
                    )
                    THEN 1 ELSE 0 END
                ), 0) AS failed_runs,

                AVG(duration_seconds)
                    AS average_duration

            FROM investigations
        """)

        return dict(cursor.fetchone())