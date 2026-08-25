from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .._checks import nonnegative_finite


@dataclass(frozen=True)
class LocalDiagnostics:
    equilibrium_residual_inf: float
    equilibrium_tolerance: float
    equilibrium_valid: bool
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
    value_tolerance: float
    gradient_tolerance: float
    eigenvalue_tolerance: float
    valid: bool

    def to_dict(self):
        return asdict(self)


def _state_dim(candidate, system) -> int:
    cdim = int(getattr(candidate, "state_dim", system.state_dim))
    if cdim != system.state_dim:
        raise ValueError(
            f"Candidate state dimension ({cdim}) does not match system state dimension "
            f"({system.state_dim})."
        )
    return cdim


def _candidate_origin_quantities(candidate, dim: int):
    origin = np.zeros(dim, dtype=float)
    v0 = np.asarray(candidate.value(origin), dtype=float)
    if v0.size != 1 or not np.all(np.isfinite(v0)):
        raise ValueError("Candidate V(0) must be one finite scalar value.")
    grad0 = np.asarray(candidate.gradient(origin), dtype=float).reshape(-1)
    if grad0.size != dim:
        raise ValueError(f"Candidate gradient has size {grad0.size}; expected {dim}.")
    if not np.all(np.isfinite(grad0)):
        raise ValueError("Candidate gradient at the origin must be finite.")
    return float(v0.item()), grad0


def decrease(candidate, system, x):
    dim = _state_dim(candidate, system)
    x = np.asarray(x, dtype=float)
    if x.ndim == 0 or x.shape[-1] != dim:
        raise ValueError(f"Expected points with last dimension {dim}, received {x.shape}.")
    if system.kind == "continuous":
        return np.einsum("...i,...i->...", candidate.gradient(x), system.evaluate(x))
    fx = system.evaluate(x)
    return candidate.value(fx) - candidate.value(x)


def local_hessian_G(
    candidate,
    system,
    *,
    equilibrium_tol: float | None = None,
    gradient_tol: float = 1e-10,
):
    """Return the Hessian of the local decrease model at the origin.

    The closed-form formulas used here require both ``f(0)=0`` and
    ``grad V(0)=0``. These preconditions are checked numerically before the
    formulas are evaluated.
    """
    dim = _state_dim(candidate, system)
    gradient_tol = nonnegative_finite(gradient_tol, "gradient_tol")
    if equilibrium_tol is None:
        equilibrium_tol = system.equilibrium_tolerance
    equilibrium_tol = nonnegative_finite(equilibrium_tol, "equilibrium_tol")

    equilibrium = system.equilibrium_diagnostics()
    if equilibrium["equilibrium_residual_inf"] > equilibrium_tol:
        raise ValueError(
            "local_hessian_G requires f(0)=0: "
            f"||f(0)||_inf={equilibrium['equilibrium_residual_inf']:.3e} exceeds "
            f"equilibrium_tol={equilibrium_tol:.3e}."
        )
    system.assert_jacobian_consistent()
    _, grad0 = _candidate_origin_quantities(candidate, dim)
    grad_inf = float(np.max(np.abs(grad0)))
    if grad_inf > gradient_tol:
        raise ValueError(
            "local_hessian_G requires grad V(0)=0: "
            f"||grad V(0)||_inf={grad_inf:.3e} exceeds gradient_tol={gradient_tol:.3e}."
        )

    Hv = np.asarray(candidate.hessian_at_origin(), dtype=float)
    J = system.jacobian_at_origin()
    if Hv.shape != (system.state_dim, system.state_dim):
        raise ValueError(
            f"Candidate Hessian has shape {Hv.shape}; expected "
            f"({system.state_dim}, {system.state_dim})."
        )
    if not np.all(np.isfinite(Hv)):
        raise ValueError("Candidate Hessian at the origin must contain only finite values.")
    if system.kind == "continuous":
        return J.T @ Hv + Hv @ J
    return J.T @ Hv @ J - Hv


def local_margins(
    candidate,
    system,
    *,
    equilibrium_tol: float | None = None,
    gradient_tol: float = 1e-10,
):
    Hv = np.asarray(candidate.hessian_at_origin(), dtype=float)
    Hg = local_hessian_G(
        candidate,
        system,
        equilibrium_tol=equilibrium_tol,
        gradient_tol=gradient_tol,
    )
    lam_v_min = float(np.min(np.linalg.eigvalsh((Hv + Hv.T) / 2.0)))
    lam_g_max = float(np.max(np.linalg.eigvalsh((Hg + Hg.T) / 2.0)))
    return lam_v_min, lam_g_max


def local_diagnostics(
    candidate,
    system,
    *,
    value_tol: float = 1e-10,
    gradient_tol: float = 1e-10,
    eigenvalue_tol: float = 1e-9,
    equilibrium_tol: float | None = None,
) -> LocalDiagnostics:
    value_tol = nonnegative_finite(value_tol, "value_tol")
    gradient_tol = nonnegative_finite(gradient_tol, "gradient_tol")
    eigenvalue_tol = nonnegative_finite(eigenvalue_tol, "eigenvalue_tol")
    if equilibrium_tol is None:
        equilibrium_tol = system.equilibrium_tolerance
    equilibrium_tol = nonnegative_finite(equilibrium_tol, "equilibrium_tol")

    dim = _state_dim(candidate, system)
    equilibrium_residual = system.equilibrium_residual_inf()
    equilibrium_valid = bool(equilibrium_residual <= equilibrium_tol)
    jacobian = system.jacobian_consistency_diagnostics()
    v0, grad0 = _candidate_origin_quantities(candidate, dim)
    v0_abs = abs(v0)
    grad_v0_inf = float(np.max(np.abs(grad0)))

    Hv = np.asarray(candidate.hessian_at_origin(), dtype=float)
    if Hv.shape != (dim, dim) or not np.all(np.isfinite(Hv)):
        raise ValueError(f"Candidate Hessian must be a finite ({dim}, {dim}) matrix.")
    lv = float(np.min(np.linalg.eigvalsh((Hv + Hv.T) / 2.0)))

    # H_G is not meaningful under the maintained closed-form formula unless the
    # equilibrium and zero-gradient preconditions hold. Record NaN instead of
    # computing a scientifically invalid eigenvalue.
    if equilibrium_valid and jacobian["jacobian_valid"] and grad_v0_inf <= gradient_tol:
        Hg = local_hessian_G(
            candidate,
            system,
            equilibrium_tol=equilibrium_tol,
            gradient_tol=gradient_tol,
        )
        lg = float(np.max(np.linalg.eigvalsh((Hg + Hg.T) / 2.0)))
    else:
        lg = float("nan")

    valid = bool(
        equilibrium_valid
        and jacobian["jacobian_valid"]
        and v0_abs <= value_tol
        and grad_v0_inf <= gradient_tol
        and lv > eigenvalue_tol
        and np.isfinite(lg)
        and lg < -eigenvalue_tol
    )
    return LocalDiagnostics(
        equilibrium_residual_inf=equilibrium_residual,
        equilibrium_tolerance=equilibrium_tol,
        equilibrium_valid=equilibrium_valid,
        jacobian_residual_inf=jacobian["jacobian_residual_inf"],
        jacobian_tolerance=jacobian["jacobian_tolerance"],
        jacobian_best_step=jacobian["jacobian_best_step"],
        jacobian_scale_diagnostics=jacobian["jacobian_scale_diagnostics"],
        jacobian_pass_count=jacobian["jacobian_pass_count"],
        jacobian_required_passes=jacobian["jacobian_required_passes"],
        jacobian_valid=jacobian["jacobian_valid"],
        v0_abs=v0_abs,
        grad_v0_inf=grad_v0_inf,
        lambda_v_min=lv,
        lambda_g_max=lg,
        value_tolerance=value_tol,
        gradient_tolerance=gradient_tol,
        eigenvalue_tolerance=eigenvalue_tol,
        valid=valid,
    )


def local_conditions_hold(candidate, system, tol=1e-9):
    tol = nonnegative_finite(tol, "tol")
    return local_diagnostics(
        candidate,
        system,
        value_tol=max(tol, 1e-10),
        gradient_tol=max(tol, 1e-10),
        eigenvalue_tol=tol,
    ).valid
