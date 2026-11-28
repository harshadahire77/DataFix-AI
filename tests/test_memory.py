from database.memory import (
    initialize_database,
    save_investigation,
    get_recent_investigations,
    get_investigation,
    get_statistics
)


def test_initialize_database(tmp_path):

    db_path = tmp_path / "test.db"

    initialize_database(db_path)

    assert db_path.exists()


def test_save_investigation(tmp_path):

    db_path = tmp_path / "test.db"

    result = {
        "status": "completed",
        "attempts": 1,
        "verification": {
            "passed": True
        }
    }

    save_investigation(
        run_id="test-run-001",
        dataset_name="sample.csv",
        mode="offline",
        result=result,
        approvals=[],
        duration_seconds=1.5,
        db_path=db_path
    )

    history = get_recent_investigations(
        db_path=db_path
    )

    assert len(history) == 1

    assert history[0]["status"] == "completed"


def test_retrieve_investigation(tmp_path):

    db_path = tmp_path / "test.db"

    save_investigation(
        run_id="test-run-002",
        dataset_name="sample.csv",
        mode="offline",
        result={
            "status": "completed",
            "verification": {
                "passed": True
            }
        },
        approvals=[],
        duration_seconds=2.0,
        db_path=db_path
    )

    result = get_investigation(
        "test-run-002",
        db_path=db_path
    )

    assert result is not None

    assert result["verification"]["passed"] is True


def test_statistics(tmp_path):

    db_path = tmp_path / "test.db"

    save_investigation(
        run_id="test-run-003",
        dataset_name="sample.csv",
        mode="offline",
        result={
            "status": "completed"
        },
        approvals=[],
        duration_seconds=1.0,
        db_path=db_path
    )

    stats = get_statistics(
        db_path=db_path
    )

    assert stats["total_runs"] == 1

    assert stats["successful_runs"] == 1

    assert stats["failed_runs"] == 0