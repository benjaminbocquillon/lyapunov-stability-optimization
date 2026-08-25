from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._checks import nonnegative_finite
from .core import decrease, local_diagnostics


@dataclass(frozen=True)
class ObjectiveDiagnostics:
    cost: float
    valid_fraction: float
    c_star: float
    lambda_v_min: float
    lambda_g_max: float
    bad_v: int
    bad_g: int
    bad_union: int


def _origin_mask(points, tol=1e-14):
    tol = nonnegative_finite(tol, "origin_tol")
    points = np.asarray(points, dtype=float)
    if points.ndim != 2:
        raise ValueError("points must be a 2-D array of state vectors.")
    if not np.all(np.isfinite(points)):
        raise ValueError("points must contain only finite values.")
    return np.linalg.norm(points, axis=1) <= tol


def estimate_c_star(
    candidate,
    system,
    points,
    *,
    value_tol: float = 1e-12,
    decrease_tol: float = 1e-12,
):
    """Conservative sampled upper bound for an admissible Lyapunov sublevel.

    The historical sampling rule lowers c at points where the decrease condition fails.
    This maintained implementation additionally refuses a positive c when a sampled
    non-origin point has V <= value_tol: such a point would belong to every positive
    full sublevel set {V < c} in the sampled domain and would violate positive
    definiteness there.
    """
    value_tol = nonnegative_finite(value_tol, "value_tol")
    decrease_tol = nonnegative_finite(decrease_tol, "decrease_tol")
    system.assert_origin_equilibrium()

    points = np.asarray(points, dtype=float)
    V = np.asarray(candidate.value(points), dtype=float)
    G = np.asarray(decrease(candidate, system, points), dtype=float)
    if V.shape != (points.shape[0],) or G.shape != (points.shape[0],):
        raise ValueError("Candidate value/decrease must return one scalar per sampled point.")
    if not np.all(np.isfinite(V)) or not np.all(np.isfinite(G)):
        raise ValueError("Candidate value/decrease returned non-finite sampled values.")
    nonzero = ~_origin_mask(points)

    if np.any(nonzero & (V <= value_tol)):
        return 0.0

    bad_g = nonzero & (G >= -decrease_tol)
    if not np.any(bad_g):
        return float("inf")

    vals = V[bad_g]
    positive = vals[vals > value_tol]
    if positive.size == 0:
        return 0.0
    return float(np.min(positive))


def sampled_search_score(
    candidate,
    system,
    points,
    method=2,
    *,
    value_tol: float = 1e-12,
    decrease_tol: float = 1e-12,
):
    value_tol = nonnegative_finite(value_tol, "value_tol")
    decrease_tol = nonnegative_finite(decrease_tol, "decrease_tol")
    system.assert_origin_equilibrium()

    local = local_diagnostics(candidate, system)
    # Positive cost means the local Lyapunov conditions have not been established.
    if not local.valid:
        lambda_g_penalty = (
            local.lambda_g_max + local.eigenvalue_tolerance
            if np.isfinite(local.lambda_g_max)
            else 1.0
        )
        penalty = max(
            local.v0_abs - local.value_tolerance,
            local.grad_v0_inf - local.gradient_tolerance,
            local.eigenvalue_tolerance - local.lambda_v_min,
            lambda_g_penalty,
            1e-12,
        )
        return ObjectiveDiagnostics(
            float(penalty),
            0.0,
            0.0,
            local.lambda_v_min,
            local.lambda_g_max,
            0,
            0,
            0,
        )

    points = np.asarray(points, dtype=float)
    V = np.asarray(candidate.value(points), dtype=float)
    G = np.asarray(decrease(candidate, system, points), dtype=float)
    if not np.all(np.isfinite(V)) or not np.all(np.isfinite(G)):
        raise ValueError("Candidate value/decrease returned non-finite sampled values.")
    nonzero = ~_origin_mask(points)
    denom = int(np.sum(nonzero))
    bad_v_mask = nonzero & (V <= value_tol)
    bad_g_mask = nonzero & (G >= -decrease_tol)
    bad_union_mask = bad_v_mask | bad_g_mask
    bad_v = int(np.sum(bad_v_mask))
    bad_g = int(np.sum(bad_g_mask))
    bad_union = int(np.sum(bad_union_mask))

    if method == 1:
        # Python normalization of the thesis P1 criterion:
        # P1 counts points satisfying V>0 AND G<0. The objective is discontinuous
        # because it is based on a finite point count.
        valid_fraction = 1.0 - bad_union / max(denom, 1)
        return ObjectiveDiagnostics(
            -valid_fraction,
            valid_fraction,
            float("nan"),
            local.lambda_v_min,
            local.lambda_g_max,
            bad_v,
            bad_g,
            bad_union,
        )

    if method != 2:
        raise ValueError("method must be 1 or 2")

    c = estimate_c_star(
        candidate,
        system,
        points,
        value_tol=value_tol,
        decrease_tol=decrease_tol,
    )
    if c <= 0.0:
        in_region = np.zeros_like(nonzero)
    elif np.isinf(c):
        in_region = nonzero & (V > value_tol) & (G < -decrease_tol)
    else:
        in_region = nonzero & (V < c) & (V > value_tol) & (G < -decrease_tol)
    fraction = float(np.sum(in_region) / max(denom, 1))
    return ObjectiveDiagnostics(
        -fraction,
        fraction,
        c,
        local.lambda_v_min,
        local.lambda_g_max,
        bad_v,
        bad_g,
        bad_union,
    )
