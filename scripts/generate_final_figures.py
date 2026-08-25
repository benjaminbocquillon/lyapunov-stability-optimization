from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from lyapunov_stability.candidates import NeuralLyapunov, QuadraticLyapunov
from lyapunov_stability.plotting import (
    plot_coarse_to_fine,
    plot_method_comparison,
    plot_region,
    plot_surfaces,
)
from lyapunov_stability.systems import (
    difficult_nonlinear,
    ncta_discrete_example3,
    tangent_continuous,
)
from lyapunov_stability.validation import validate_coarse_to_fine

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "data"
FIGURES = ROOT / "results" / "figures"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_tree_sha256() -> str:
    files = sorted((ROOT / "src").rglob("*.py")) + sorted((ROOT / "scripts").glob("*.py"))
    files += [ROOT / "pyproject.toml", ROOT / "requirements-repro.txt"]
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda item: str(item.relative_to(ROOT))):
        rel = str(path.relative_to(ROOT)).encode("utf-8")
        digest.update(rel + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _seed_row(path: Path, seed: int):
    rows = _load_json(path)
    matches = [row for row in rows if int(row["seed"]) == int(seed)]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one seed={seed} row in {path}.")
    return matches[0]


def _candidate(row):
    theta = np.asarray(row["parameters"], dtype=float)
    if row["candidate"] == "QuadraticLyapunov":
        return QuadraticLyapunov.from_parameters(theta)
    if row["candidate"] == "NeuralLyapunov":
        # Maintained neural parameterization has K*(state_dim+2) parameters and
        # every bundled figure is 2-D.
        hidden_dim = theta.size // 4
        return NeuralLyapunov.from_parameters(theta, hidden_dim=hidden_dim, state_dim=2)
    raise ValueError(f"Unsupported candidate type in figure data: {row['candidate']}")


def _system(row):
    if row["system_name"] == "difficult_nonlinear":
        return difficult_nonlinear()
    if row["system_name"] == "ncta_discrete_example3":
        return ncta_discrete_example3()
    if row["system_name"] == "tangent_continuous":
        return tangent_continuous()
    raise ValueError(f"Unsupported system in figure data: {row['system_name']}")


def _revalidate(row):
    candidate = _candidate(row)
    system = _system(row)
    stored = row["validation"]
    audit = stored["audit"]
    validation = validate_coarse_to_fine(
        candidate,
        system,
        limit=float(row["search_limit"]),
        resolutions=tuple(row["refinement_resolutions"]),
        level_set_safety_factor=float(stored["level_set_safety_factor"]),
        audit_sample_count=int(row["audit_sample_count"]),
        audit_seed=int(row["audit_seed"]),
        boundary_samples_per_edge=int(audit["boundary_samples_per_edge"]),
        value_tol=float(row["value_tolerance"]),
        decrease_tol=float(row["decrease_tolerance"]),
    )
    expected_fraction = float(stored["reported_grid"]["retained_fraction"])
    if not np.isclose(validation.reported_grid.retained_fraction, expected_fraction, atol=1e-15):
        raise RuntimeError(
            "Figure revalidation does not match the versioned reported-grid fraction."
        )
    if validation.validation_status != stored["validation_status"]:
        raise RuntimeError("Figure revalidation status does not match the versioned JSON.")
    return candidate, system, validation


def _manifest_entry(figure, source, row, validation, *, method=None):
    figure_path = ROOT / figure
    return {
        "figure": figure,
        "figure_sha256": _sha256(figure_path),
        "data_source": str(source.relative_to(ROOT)),
        "data_source_sha256": _sha256(source),
        "seed": int(row["seed"]),
        "budget": row["budget"],
        "system": row["system_name"],
        "method": int(row["method"]) if method is None else method,
        "validation_status": validation.validation_status,
    }


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)

    method1_path = DATA / "method1_quadratic_10seeds.json"
    method2_path = DATA / "method2_quadratic_10seeds.json"
    discrete_path = DATA / "discrete_neural_10seeds.json"
    diagnostic_path = DATA / "figure_continuous_neural_seed71_quick.json"

    row1 = _seed_row(method1_path, 0)
    row2 = _seed_row(method2_path, 0)
    c1, _, v1 = _revalidate(row1)
    c2, _, v2 = _revalidate(row2)
    del c1, c2
    plot_method_comparison(
        v1,
        v2,
        FIGURES / "method1_vs_method2.png",
        note=(
            "Representative run (seed=0). Ten-seed statistics are reported "
            "separately in the README."
        ),
    )

    diagnostic_row = _load_json(diagnostic_path)
    cc, sc, vc = _revalidate(diagnostic_row)
    plot_coarse_to_fine(cc, sc, vc, FIGURES / "coarse_to_fine.png")
    plot_surfaces(
        cc,
        sc,
        float(diagnostic_row["search_limit"]),
        FIGURES / "continuous_neural_surfaces.png",
        validation_status=vc.validation_status,
    )

    discrete_row = _seed_row(discrete_path, 0)
    cd, sd, vd = _revalidate(discrete_row)
    plot_region(
        vd,
        "Discrete-time NCTA benchmark",
        FIGURES / "discrete_region.png",
        note="Representative run (seed=0). Search-box limited; no conclusion outside [-1,1]^2.",
    )
    plot_surfaces(
        cd,
        sd,
        float(discrete_row["search_limit"]),
        FIGURES / "discrete_surfaces.png",
        validation_status=vd.validation_status,
    )

    manifest = {
        "schema_version": 2,
        "note": "Figures are regenerated from versioned candidate parameters; GA/PSO is not rerun.",
        "source_tree_sha256": _source_tree_sha256(),
        "figures": [
            {
                "figure": "results/figures/method1_vs_method2.png",
                "figure_sha256": _sha256(FIGURES / "method1_vs_method2.png"),
                "data_sources": [
                    str(method1_path.relative_to(ROOT)),
                    str(method2_path.relative_to(ROOT)),
                ],
                "data_source_sha256": [_sha256(method1_path), _sha256(method2_path)],
                "seed": 0,
                "budget": "full",
                "system": row1["system_name"],
                "method": [1, 2],
                "validation_status": [v1.validation_status, v2.validation_status],
            },
            _manifest_entry(
                "results/figures/coarse_to_fine.png",
                diagnostic_path,
                diagnostic_row,
                vc,
            ),
            _manifest_entry(
                "results/figures/continuous_neural_surfaces.png",
                diagnostic_path,
                diagnostic_row,
                vc,
            ),
            _manifest_entry(
                "results/figures/discrete_region.png",
                discrete_path,
                discrete_row,
                vd,
            ),
            _manifest_entry(
                "results/figures/discrete_surfaces.png",
                discrete_path,
                discrete_row,
                vd,
            ),
        ],
    }
    (DATA / "figure_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        "generated:",
        *sorted(str(p.relative_to(ROOT)) for p in FIGURES.glob("*.png")),
        f"manifest: {(DATA / 'figure_manifest.json').relative_to(ROOT)}",
        sep="\n- ",
    )


if __name__ == "__main__":
    main()
