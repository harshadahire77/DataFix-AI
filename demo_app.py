import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent

runpy.run_path(
    str(ROOT / "app.py"),
    init_globals={"PUBLIC_DEMO": True},
    run_name="__main__"
)