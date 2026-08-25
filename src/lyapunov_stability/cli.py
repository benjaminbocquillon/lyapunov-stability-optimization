from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .experiments import (
    ScientificValidationError,
    continuous_neural,
    difficult_quadratic,
    discrete_neural,
    pendulum_quadratic,
)

EXPERIMENTS = {
    "continuous": continuous_neural,
    "discrete": discrete_neural,
    "method1": lambda seed, budget: difficult_quadratic(1, seed, budget),
    "method2": lambda seed, budget: difficult_quadratic(2, seed, budget),
    "pendulum": pendulum_quadratic,
}


def _format_status(name, result):
    validation = result.validation
    audit = validation["audit"]
    grid = validation["reported_grid"]
    status = validation["validation_status"].replace("_", "-")
    grid_fraction = 100.0 * grid["retained_fraction"]
    audit_fraction = 100.0 * audit["sampled_sublevel_fraction"]
    outside = (
        "no conclusion outside the sampled box"
        if audit["search_box_limited"]
        else "outside=no conclusion"
    )
    return (
        f"{name}: status={status}; reported_grid={grid_fraction:.2f}%; "
        f"audit_full_sublevel={audit_fraction:.2f}%; audit_points={audit['sample_count']}; "
        f"bad_union={audit['bad_union_inside']}; {outside}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Reproduce sampled Lyapunov stability optimization experiments."
    )
    parser.add_argument("experiment", choices=[*EXPERIMENTS, "all"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    budget = "quick" if args.quick else "full"
    names = list(EXPERIMENTS) if args.experiment == "all" else [args.experiment]
    results = []

    try:
        for name in names:
            result, _, _ = EXPERIMENTS[name](args.seed, budget)
            results.append(result.to_dict())
            print(_format_status(name, result))
            if not result.validation.get("reportable", False):
                print(
                    f"scientific-validation-error: frozen audit did not validate {name}",
                    file=sys.stderr,
                )
                return 3
    except ScientificValidationError as exc:
        print(f"scientific-validation-error: {exc}", file=sys.stderr)
        return 2

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
