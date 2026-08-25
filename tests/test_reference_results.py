import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "data"
EXPERIMENT_FILES = {
    "continuous_neural": "continuous_neural_10seeds.json",
    "discrete_neural": "discrete_neural_10seeds.json",
    "method1_quadratic": "method1_quadratic_10seeds.json",
    "method2_quadratic": "method2_quadratic_10seeds.json",
}


def _rows(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def _fractions(rows):
    return np.asarray(
        [row["validation"]["reported_grid"]["retained_fraction"] for row in rows],
        dtype=float,
    )


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_tree_sha256():
    files = sorted((ROOT / "src").rglob("*.py")) + sorted((ROOT / "scripts").glob("*.py"))
    files += [ROOT / "pyproject.toml", ROOT / "requirements-repro.txt"]
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda item: str(item.relative_to(ROOT))):
        rel = str(path.relative_to(ROOT)).encode("utf-8")
        digest.update(rel + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def test_committed_summary_matches_all_four_seed_groups():
    summary = json.loads((DATA / "final_summary.json").read_text(encoding="utf-8"))
    means = {}
    for key, filename in EXPERIMENT_FILES.items():
        rows = _rows(filename)
        assert [int(row["seed"]) for row in rows] == list(range(10))
        values = _fractions(rows)
        means[key] = float(np.mean(values))
        row = summary[key]
        assert row["n_seeds"] == 10
        assert row["statistics_std_ddof"] == 0
        assert np.isclose(row["mean_reported_grid_fraction"], np.mean(values))
        assert np.isclose(row["std_reported_grid_fraction"], np.std(values, ddof=0))
        assert np.isclose(row["min_reported_grid_fraction"], np.min(values))
        assert np.isclose(row["max_reported_grid_fraction"], np.max(values))
        assert row["audit_pass_runs"] == sum(
            bool(item["validation"]["reportable"]) for item in rows
        )
        assert row["search_box_limited_runs"] == sum(
            bool(item["validation"]["audit"]["search_box_limited"]) for item in rows
        )
        assert row["enclosed_level_set_runs"] == sum(
            bool(item["validation"]["audit"]["level_set_enclosed"]) for item in rows
        )
        for item in rows:
            assert item["local_valid"]
            assert item["equilibrium_valid"]
            assert item["jacobian_valid"]
            assert item["jacobian_pass_count"] >= item["jacobian_required_passes"]
            assert item["validation"]["audit"]["bad_union_inside"] == 0
            assert item["validation"]["audit"]["region_definition"] == (
                "full_sampled_sublevel_V_lt_c"
            )
            environment = item["environment"]
            assert environment["platform_system"]
            assert environment["machine"]
            assert environment["architecture"]
            assert environment["numpy_linear_algebra"]["blas"]["name"]
            assert environment["numpy_linear_algebra"]["lapack"]["name"]

    assert np.isclose(
        summary["method2_over_method1_ratio_reported_grid"],
        means["method2_quadratic"] / means["method1_quadratic"],
    )


def test_reference_statuses_match_documented_protocol():
    continuous = _rows(EXPERIMENT_FILES["continuous_neural"])
    discrete = _rows(EXPERIMENT_FILES["discrete_neural"])
    method1 = _rows(EXPERIMENT_FILES["method1_quadratic"])
    method2 = _rows(EXPERIMENT_FILES["method2_quadratic"])
    assert {row["validation"]["validation_status"] for row in continuous} == {
        "search_box_limited"
    }
    assert {row["validation"]["validation_status"] for row in discrete} == {
        "search_box_limited"
    }
    assert {row["validation"]["validation_status"] for row in method1} == {
        "sampled_enclosed"
    }
    assert {row["validation"]["validation_status"] for row in method2} == {
        "sampled_enclosed"
    }


def test_figure_manifest_hashes_match_committed_artifacts():
    manifest = json.loads((DATA / "figure_manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_tree_sha256"] == _source_tree_sha256()
    expected_figures = {
        "results/figures/method1_vs_method2.png",
        "results/figures/coarse_to_fine.png",
        "results/figures/continuous_neural_surfaces.png",
        "results/figures/discrete_region.png",
        "results/figures/discrete_surfaces.png",
    }
    assert {entry["figure"] for entry in manifest["figures"]} == expected_figures

    for entry in manifest["figures"]:
        assert _sha256(ROOT / entry["figure"]) == entry["figure_sha256"]
        if "data_source" in entry:
            source = ROOT / entry["data_source"]
            assert _sha256(source) == entry["data_source_sha256"]
            payload = json.loads(source.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                row = next(item for item in payload if int(item["seed"]) == int(entry["seed"]))
            else:
                row = payload
            assert row["validation"]["validation_status"] == entry["validation_status"]
        else:
            assert len(entry["data_sources"]) == len(entry["data_source_sha256"])
            statuses = []
            for source_name, expected in zip(
                entry["data_sources"], entry["data_source_sha256"]
            ):
                source = ROOT / source_name
                assert _sha256(source) == expected
                payload = json.loads(source.read_text(encoding="utf-8"))
                row = next(
                    item for item in payload if int(item["seed"]) == int(entry["seed"])
                )
                statuses.append(row["validation"]["validation_status"])
            assert statuses == entry["validation_status"]
