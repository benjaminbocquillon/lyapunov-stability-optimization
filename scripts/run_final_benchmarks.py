from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from lyapunov_stability.experiments import continuous_neural, difficult_quadratic, discrete_neural

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "data"
NAMES = (
    "continuous_neural",
    "discrete_neural",
    "method1_quadratic",
    "method2_quadratic",
)


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _run_named(name: str, seed: int):
    if name == "continuous_neural":
        return continuous_neural(seed, "full")[0].to_dict()
    if name == "discrete_neural":
        return discrete_neural(seed, "full")[0].to_dict()
    if name == "method1_quadratic":
        return difficult_quadratic(1, seed, "full")[0].to_dict()
    if name == "method2_quadratic":
        return difficult_quadratic(2, seed, "full")[0].to_dict()
    raise ValueError(name)


def _summary(rows):
    grid_fracs = [x["validation"]["reported_grid"]["retained_fraction"] for x in rows]
    audit_fracs = [
        x["validation"]["audit"]["sampled_sublevel_fraction"] for x in rows
    ]
    audit_pass = [x["validation"]["reportable"] for x in rows]
    limited = [x["validation"]["audit"]["search_box_limited"] for x in rows]
    enclosed = [x["validation"]["audit"]["level_set_enclosed"] for x in rows]
    times = [x["elapsed_s"] for x in rows]
    evaluations = [x["optimizer_evaluations"] for x in rows]
    return {
        "n_seeds": len(rows),
        "statistics_std_ddof": 0,
        "mean_reported_grid_fraction": statistics.mean(grid_fracs),
        "std_reported_grid_fraction": statistics.pstdev(grid_fracs),
        "min_reported_grid_fraction": min(grid_fracs),
        "max_reported_grid_fraction": max(grid_fracs),
        "mean_frozen_audit_full_sublevel_fraction": statistics.mean(audit_fracs),
        "audit_pass_runs": sum(audit_pass),
        "enclosed_level_set_runs": sum(enclosed),
        "search_box_limited_runs": sum(limited),
        "mean_search_seconds": statistics.mean(times),
        "optimization_protocol": {
            "budget": rows[0]["budget"],
            "search_limit": rows[0]["search_limit"],
            "coarse_resolution": rows[0]["coarse_resolution"],
            "refinement_resolutions": rows[0]["refinement_resolutions"],
            "optimizer": rows[0]["optimizer"],
            "optimizer_hyperparameters": rows[0]["optimizer_hyperparameters"],
            "optimizer_evaluations": sorted(set(evaluations)),
            "parameter_bounds": rows[0]["parameter_bounds"],
        },
        "validation_protocol": {
            "equilibrium_tolerance": rows[0]["equilibrium_tolerance"],
            "jacobian_atol": rows[0]["jacobian_atol"],
            "jacobian_rtol": rows[0]["jacobian_rtol"],
            "jacobian_steps": rows[0]["jacobian_steps"],
            "jacobian_required_passes": rows[0]["jacobian_required_passes"],
            "level_set_safety_factor": rows[0]["validation"]["level_set_safety_factor"],
            "value_tolerance": rows[0]["value_tolerance"],
            "decrease_tolerance": rows[0]["decrease_tolerance"],
            "local_value_tolerance": rows[0]["local_value_tolerance"],
            "local_gradient_tolerance": rows[0]["local_gradient_tolerance"],
            "local_eigenvalue_tolerance": rows[0]["local_eigenvalue_tolerance"],
            "audit_kind": rows[0]["validation"]["audit"]["kind"],
            "audit_region_definition": rows[0]["validation"]["audit"]["region_definition"],
            "audit_sample_count": rows[0]["audit_sample_count"],
            "audit_seed": rows[0]["audit_seed"],
            "boundary_samples_per_edge": rows[0]["validation"]["audit"][
                "boundary_samples_per_edge"
            ],
        },
        "environment": rows[0]["environment"],
    }


def _normalized_result(row):
    row = copy.deepcopy(row)
    row.pop("elapsed_s", None)
    row.pop("environment", None)
    return row


def _normalized_summary(summary):
    summary = copy.deepcopy(summary)
    for name in NAMES:
        if name in summary:
            summary[name].pop("mean_search_seconds", None)
            summary[name].pop("environment", None)
    return summary


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _compare(name: str, generated, committed, normalizer) -> None:
    if normalizer(generated) != normalizer(committed):
        raise SystemExit(
            f"Reference verification failed for {name}: deterministic scientific fields differ."
        )


def _run_all():
    workers = max(1, int(os.environ.get("LYAPUNOV_BENCHMARK_WORKERS", "4")))
    payloads = {}
    summary = {}
    for name in NAMES:
        print(f"\n{name}", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_run_named, [name] * 10, range(10)))
        rows.sort(key=lambda row: int(row["seed"]))
        for row in rows:
            grid = row["validation"]["reported_grid"]
            audit = row["validation"]["audit"]
            print(
                row["seed"],
                f"grid={100 * grid['retained_fraction']:.2f}%",
                f"audit_full_sublevel={100 * audit['sampled_sublevel_fraction']:.2f}%",
                f"status={audit['validation_status']}",
                f"bad_union={audit['bad_union_inside']}",
                f"{row['elapsed_s']:.2f}s",
                flush=True,
            )
        payloads[f"{name}_10seeds.json"] = rows
        summary[name] = _summary(rows)

    summary["method2_over_method1_ratio_reported_grid"] = (
        summary["method2_quadratic"]["mean_reported_grid_fraction"]
        / summary["method1_quadratic"]["mean_reported_grid_fraction"]
    )
    payloads["final_summary.json"] = summary

    diagnostic, _, _ = continuous_neural(seed=71, budget="quick")
    payloads["figure_continuous_neural_seed71_quick.json"] = diagnostic.to_dict()
    return payloads


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate or verify the committed deterministic reference experiments."
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help=(
            "rerun all reference experiments and compare deterministic scientific fields "
            "without rewriting committed JSON; runtime/environment metadata are ignored"
        ),
    )
    args = parser.parse_args(argv)
    payloads = _run_all()

    if args.verify:
        for filename, generated in payloads.items():
            committed = _load(OUT / filename)
            if filename == "final_summary.json":
                _compare(filename, generated, committed, _normalized_summary)
            else:
                _compare(
                    filename,
                    generated,
                    committed,
                    lambda rows: (
                        [_normalized_result(row) for row in rows]
                        if isinstance(rows, list)
                        else _normalized_result(rows)
                    ),
                )
        print("\nReference verification passed: deterministic scientific fields match.")
        return

    OUT.mkdir(parents=True, exist_ok=True)
    for filename, payload in payloads.items():
        _write_json(OUT / filename, payload)

    print("\nSUMMARY")
    print(json.dumps(payloads["final_summary.json"], indent=2))


if __name__ == "__main__":
    main()
