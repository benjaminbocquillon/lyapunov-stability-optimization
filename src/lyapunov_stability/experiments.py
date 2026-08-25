from __future__ import annotations

import platform
import time
from dataclasses import asdict, dataclass

import matplotlib
import numpy as np
import torch

from .candidates import NeuralLyapunov, QuadraticLyapunov
from .optimization import genetic_algorithm, particle_swarm
from .stability import local_diagnostics, sampled_search_score
from .systems import (
    damped_pendulum,
    difficult_nonlinear,
    ncta_discrete_example3,
    tangent_continuous,
)
from .validation import rectangular_grid, validate_coarse_to_fine


class ScientificValidationError(RuntimeError):
    """Raised when a candidate cannot support the stated sampled Lyapunov conclusion."""


@dataclass
class ExperimentResult:
    name: str
    seed: int
    method: int
    optimizer: str
    candidate: str
    system_name: str
    budget: str
    search_limit: float
    coarse_resolution: int
    refinement_resolutions: list[int]
    audit_sample_count: int
    audit_seed: int
    value_tolerance: float
    decrease_tolerance: float
    local_value_tolerance: float
    local_gradient_tolerance: float
    local_eigenvalue_tolerance: float
    objective: float
    elapsed_s: float
    optimizer_evaluations: int
    optimizer_hyperparameters: dict
    parameter_bounds: list[list[float]]
    optimizer_completed: bool
    optimizer_message: str
    local_valid: bool
    equilibrium_residual_inf: float
    equilibrium_tolerance: float
    equilibrium_valid: bool
    jacobian_atol: float
    jacobian_rtol: float
    jacobian_steps: list[float]
    jacobian_residual_inf: float
    jacobian_tolerance: float
    jacobian_best_step: float
    jacobian_scale_diagnostics: list[dict]
    jacobian_pass_count: int
    jacobian_required_passes: int
    jacobian_valid: bool
    v0_abs: float
    grad_v0_inf: float
    lambda_v_min: float
    lambda_g_max: float
    validation: dict
    parameters: list[float]
    environment: dict

    def to_dict(self):
        return asdict(self)


def _numpy_linalg_metadata():
    config = getattr(np.__config__, "CONFIG", {})
    dependencies = config.get("Build Dependencies", {}) if isinstance(config, dict) else {}

    def compact(name):
        item = dependencies.get(name, {})
        if not isinstance(item, dict):
            return {}
        return {
            key: item[key]
            for key in ("name", "version", "openblas configuration")
            if item.get(key) not in (None, "")
        }

    return {"blas": compact("blas"), "lapack": compact("lapack")}


def _environment_metadata():
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform_system": platform.system(),
        "platform_release": platform.release(),
        "machine": platform.machine(),
        "architecture": platform.architecture()[0],
        "numpy": np.__version__,
        "numpy_linear_algebra": _numpy_linalg_metadata(),
        "torch": torch.__version__,
        "matplotlib": matplotlib.__version__,
    }


def _assert_local_candidate(candidate, system):
    local = local_diagnostics(candidate, system)
    if not local.valid:
        raise ScientificValidationError(
            "Candidate rejected by local Lyapunov checks: "
            f"||f(0)||inf={local.equilibrium_residual_inf:.3e} "
            f"(tol {local.equilibrium_tolerance:.1e}), "
            f"||J_fd-J||inf={local.jacobian_residual_inf:.3e} "
            f"(tol {local.jacobian_tolerance:.1e}), "
            f"|V(0)|={local.v0_abs:.3e} (tol {local.value_tolerance:.1e}), "
            f"||grad V(0)||inf={local.grad_v0_inf:.3e} "
            f"(tol {local.gradient_tolerance:.1e}), "
            f"lambda_min(H_V)={local.lambda_v_min:.6e}, "
            f"lambda_max(H_G)={local.lambda_g_max:.6e}."
        )
    return local


def _run(name, system, builder, bounds, method, optimizer, seed, limit, budget="full"):
    try:
        system.assert_origin_equilibrium()
    except ValueError as exc:
        raise ScientificValidationError(str(exc)) from exc

    coarse_resolution = 21
    refinement_resolutions = (21, 101, 201)
    audit_sample_count = 100_000
    audit_seed = 20260825
    _, _, _, points = rectangular_grid(limit, coarse_resolution)

    def obj(theta):
        return sampled_search_score(builder(theta), system, points, method=method).cost

    t0 = time.perf_counter()
    if optimizer == "GA":
        kw = (
            dict(population_size=36, generations=16)
            if budget == "quick"
            else dict(population_size=72, generations=38)
        )
        opt = genetic_algorithm(obj, bounds, seed=seed, **kw)
    elif optimizer == "PSO":
        kw = (
            dict(swarm_size=36, iterations=20)
            if budget == "quick"
            else dict(swarm_size=72, iterations=48)
        )
        opt = particle_swarm(obj, bounds, seed=seed, **kw)
    else:
        raise ValueError(optimizer)
    elapsed = time.perf_counter() - t0

    if not opt.success:
        raise ScientificValidationError(f"Optimizer did not complete successfully: {opt.message}")

    candidate = builder(opt.x)
    local = _assert_local_candidate(candidate, system)
    validation = validate_coarse_to_fine(
        candidate,
        system,
        limit=limit,
        resolutions=refinement_resolutions,
        audit_sample_count=audit_sample_count,
        audit_seed=audit_seed,
    )
    return (
        ExperimentResult(
            name=name,
            seed=seed,
            method=method,
            optimizer=optimizer,
            candidate=candidate.__class__.__name__,
            system_name=system.name,
            budget=budget,
            search_limit=limit,
            coarse_resolution=coarse_resolution,
            refinement_resolutions=list(refinement_resolutions),
            audit_sample_count=audit_sample_count,
            audit_seed=audit_seed,
            value_tolerance=validation.reported_grid.value_tolerance,
            decrease_tolerance=validation.reported_grid.decrease_tolerance,
            local_value_tolerance=local.value_tolerance,
            local_gradient_tolerance=local.gradient_tolerance,
            local_eigenvalue_tolerance=local.eigenvalue_tolerance,
            objective=opt.fun,
            elapsed_s=elapsed,
            optimizer_evaluations=opt.evaluations,
            optimizer_hyperparameters={
                k: (int(v) if isinstance(v, int) else float(v)) for k, v in kw.items()
            },
            parameter_bounds=[[float(a), float(b)] for a, b in bounds],
            optimizer_completed=opt.success,
            optimizer_message=opt.message,
            local_valid=local.valid,
            equilibrium_residual_inf=local.equilibrium_residual_inf,
            equilibrium_tolerance=local.equilibrium_tolerance,
            equilibrium_valid=local.equilibrium_valid,
            jacobian_atol=system.jacobian_atol,
            jacobian_rtol=system.jacobian_rtol,
            jacobian_steps=[float(step) for step in system.jacobian_steps],
            jacobian_residual_inf=local.jacobian_residual_inf,
            jacobian_tolerance=local.jacobian_tolerance,
            jacobian_best_step=local.jacobian_best_step,
            jacobian_scale_diagnostics=local.jacobian_scale_diagnostics,
            jacobian_pass_count=local.jacobian_pass_count,
            jacobian_required_passes=local.jacobian_required_passes,
            jacobian_valid=local.jacobian_valid,
            v0_abs=local.v0_abs,
            grad_v0_inf=local.grad_v0_inf,
            lambda_v_min=local.lambda_v_min,
            lambda_g_max=local.lambda_g_max,
            validation=validation.to_dict(),
            parameters=opt.x.tolist(),
            environment=_environment_metadata(),
        ),
        candidate,
        validation,
    )


def continuous_neural(seed=0, budget="full"):
    hidden_dim = 12
    dim = hidden_dim * 4
    return _run(
        "continuous_neural_tangent",
        tangent_continuous(),
        lambda t: NeuralLyapunov.from_parameters(t, hidden_dim, 2),
        [(-2, 2)] * dim,
        2,
        "GA",
        seed,
        1.0,
        budget,
    )


def discrete_neural(seed=0, budget="full"):
    hidden_dim = 12
    dim = hidden_dim * 4
    return _run(
        "discrete_neural_ncta_example3",
        ncta_discrete_example3(),
        lambda t: NeuralLyapunov.from_parameters(t, hidden_dim, 2),
        [(-3, 3)] * dim,
        2,
        "PSO",
        seed,
        1.0,
        budget,
    )


def difficult_quadratic(method=2, seed=0, budget="full"):
    return _run(
        f"difficult_quadratic_method{method}",
        difficult_nonlinear(),
        QuadraticLyapunov.from_parameters,
        [(-1.5, 1.5), (-2, 2), (-1.5, 1.5)],
        method,
        "GA",
        seed,
        1.5,
        budget,
    )


def pendulum_quadratic(seed=0, budget="quick"):
    return _run(
        "damped_pendulum_quadratic",
        damped_pendulum(),
        QuadraticLyapunov.from_parameters,
        [(-1.5, 1.5), (-2, 2), (-1.5, 1.5)],
        2,
        "GA",
        seed,
        1.0,
        budget,
    )
