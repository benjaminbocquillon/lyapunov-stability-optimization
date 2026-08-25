import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _snapshot_results():
    root = ROOT / "results"
    return {
        path.relative_to(ROOT): (path.stat().st_mtime_ns, path.stat().st_size)
        for path in root.rglob("*")
        if path.is_file()
    }


def test_importing_repository_scripts_has_no_file_side_effects():
    before = _snapshot_results()
    runpy.run_path(str(ROOT / "scripts" / "run_final_benchmarks.py"), run_name="not_main")
    runpy.run_path(str(ROOT / "scripts" / "generate_final_figures.py"), run_name="not_main")
    after = _snapshot_results()
    assert after == before
