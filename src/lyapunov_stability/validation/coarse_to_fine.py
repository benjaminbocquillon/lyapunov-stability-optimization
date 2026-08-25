from __future__ import annotations

from dataclasses import asdict, dataclass
from numbers import Integral

import numpy as np

from .._checks import nonnegative_finite
from ..stability import decrease, estimate_c_star, local_diagnostics
from .grids import rectangular_grid


@dataclass
class ValidationLevel:
    resolution: int
    c_star: float
    retained_points: int
    total_nonzero: int
    retained_fraction: float
    bad_v_inside: int
    bad_g_inside: int
    bad_union_inside: int
    value_tolerance: float
    decrease_tolerance: float
    touches_search_boundary: bool
    level_set_enclosed: bool
    search_box_limited: bool
    validation_status: str

    def to_dict(self):
        d = asdict(self)
        if np.isinf(d["c_star"]):
            d["c_star"] = None
        return d


@dataclass
class AuditResult:
    kind: str
    region_definition: str
    sample_count: int
    seed: int
    boundary_samples_per_edge: int
    frozen_c_star: float
    sampled_sublevel_points: int
    sampled_sublevel_fraction: float
    bad_v_inside: int
    bad_g_inside: int
    bad_union_inside: int
    value_tolerance: float
    decrease_tolerance: float
    touches_search_boundary: bool
    level_set_enclosed: bool
    search_box_limited: bool
    validation_status: str

    def to_dict(self):
        d = asdict(self)
        if np.isinf(d["frozen_c_star"]):
            d["frozen_c_star"] = None
        return d


@dataclass
class ValidationResult:
    levels: list[ValidationLevel]
    reported_grid: ValidationLevel
    audit: AuditResult
    local: dict
    refined_c_star: float
    reported_c_star: float
    level_set_safety_factor: float
    final_mask: np.ndarray
    final_V: np.ndarray
    final_G: np.ndarray
    final_points: np.ndarray
    final_axes: np.ndarray

    @property
    def validation_status(self):
        return self.audit.validation_status

    @property
    def reportable(self):
        return self.audit.validation_status in {"sampled_enclosed", "search_box_limited"}

    def to_dict(self):
        refined = None if np.isinf(self.refined_c_star) else self.refined_c_star
        reported = None if np.isinf(self.reported_c_star) else self.reported_c_star
        return {
            "local": self.local,
            "levels": [x.to_dict() for x in self.levels],
            "reported_grid": self.reported_grid.to_dict(),
            "refined_c_star": refined,
            "reported_c_star": reported,
            "level_set_safety_factor": self.level_set_safety_factor,
            "audit": self.audit.to_dict(),
            "validation_status": self.validation_status,
            "reportable": self.reportable,
        }


def _validate_c_star(c_star) -> float:
    c_star = float(c_star)
    if np.isnan(c_star):
        raise ValueError("c_star must not be NaN.")
    return c_star


def _validate_planar(candidate, system):
    if system.state_dim != 2:
        raise ValueError(
            "The current grid/level-set validator is specialized to state_dim == 2."
        )
    cdim = int(getattr(candidate, "state_dim", system.state_dim))
    if cdim != 2:
        raise ValueError("The current grid/level-set validator requires a 2-D candidate.")


def _validate_resolutions(resolutions):
    resolutions = tuple(resolutions)
    if not resolutions:
        raise ValueError("At least one refinement resolution is required.")
    parsed = []
    for resolution in resolutions:
        if isinstance(resolution, bool) or not isinstance(resolution, Integral):
            raise TypeError("All refinement resolutions must be odd integers >= 3.")
        resolution = int(resolution)
        if resolution < 3 or resolution % 2 == 0:
            raise ValueError("All refinement resolutions must be odd integers >= 3.")
        parsed.append(resolution)
    if any(b <= a for a, b in zip(parsed, parsed[1:])):
        raise ValueError("Refinement resolutions must be strictly increasing.")
    return tuple(parsed)


def _connected_to_origin(mask, resolution):
    mask2 = np.asarray(mask, dtype=bool).reshape(resolution, resolution)
    center = resolution // 2
    allowed = mask2.copy()
    allowed[center, center] = True
    seen = np.zeros_like(allowed, dtype=bool)
    stack = [(center, center)]
    seen[center, center] = True
    while stack:
        i, j = stack.pop()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ni, nj = i + di, j + dj
            if (
                0 <= ni < resolution
                and 0 <= nj < resolution
                and allowed[ni, nj]
                and not seen[ni, nj]
            ):
                seen[ni, nj] = True
                stack.append((ni, nj))
    return seen.ravel()


def _touches_boundary(mask, resolution):
    m = np.asarray(mask, dtype=bool).reshape(resolution, resolution)
    return bool(m[0, :].any() or m[-1, :].any() or m[:, 0].any() or m[:, -1].any())


def _fixed_grid_evaluation(
    candidate,
    system,
    *,
    limit,
    resolution,
    c_star,
    value_tol,
    decrease_tol,
):
    c_star = _validate_c_star(c_star)
    value_tol = nonnegative_finite(value_tol, "value_tol")
    decrease_tol = nonnegative_finite(decrease_tol, "decrease_tol")
    axes, _, _, points = rectangular_grid(limit, resolution)
    V = np.asarray(candidate.value(points), dtype=float)
    G = np.asarray(decrease(candidate, system, points), dtype=float)
    if V.shape != (points.shape[0],) or G.shape != (points.shape[0],):
        raise ValueError("Candidate value/decrease must return one scalar per sampled point.")
    if not np.all(np.isfinite(V)) or not np.all(np.isfinite(G)):
        raise ValueError("Candidate value/decrease returned non-finite sampled values.")
    nonzero = np.linalg.norm(points, axis=1) > 1e-14

    if c_star <= 0.0:
        raw_level = np.zeros(points.shape[0], dtype=bool)
    elif np.isinf(c_star):
        raw_level = np.ones(points.shape[0], dtype=bool)
    else:
        # The region is constructed from the sublevel condition only; the
        # Lyapunov inequalities are checked independently afterwards.
        raw_level = V < c_star

    connected = _connected_to_origin(raw_level, resolution)
    inside_nonzero = connected & nonzero
    bad_v_mask = inside_nonzero & (V <= value_tol)
    bad_g_mask = inside_nonzero & (G >= -decrease_tol)
    bad_union_mask = bad_v_mask | bad_g_mask

    retained_points = int(np.sum(inside_nonzero))
    total_nonzero = int(np.sum(nonzero))
    touches = _touches_boundary(connected, resolution) if retained_points else False
    enclosed = bool(retained_points > 0 and not touches and not np.isinf(c_star))
    limited = bool(touches or np.isinf(c_star))
    bad_union = int(np.sum(bad_union_mask))

    if c_star <= 0.0 or retained_points == 0:
        status = "no_admissible_region"
    elif bad_union:
        status = "sampled_violation"
    elif limited:
        status = "search_box_limited"
    else:
        status = "sampled_enclosed"

    return {
        "axes": axes,
        "points": points,
        "V": V,
        "G": G,
        "mask": connected,
        "retained_points": retained_points,
        "total_nonzero": total_nonzero,
        "retained_fraction": retained_points / max(total_nonzero, 1),
        "bad_v_inside": int(np.sum(bad_v_mask)),
        "bad_g_inside": int(np.sum(bad_g_mask)),
        "bad_union_inside": bad_union,
        "touches_search_boundary": touches,
        "level_set_enclosed": enclosed,
        "search_box_limited": limited,
        "validation_status": status,
    }


def _boundary_points(limit, samples_per_edge):
    axis = np.linspace(-limit, limit, int(samples_per_edge))
    top = np.column_stack([axis, np.full_like(axis, limit)])
    bottom = np.column_stack([axis, np.full_like(axis, -limit)])
    left = np.column_stack([np.full_like(axis, -limit), axis])
    right = np.column_stack([np.full_like(axis, limit), axis])
    return np.vstack([top, bottom, left, right])


def _random_frozen_audit(
    candidate,
    system,
    *,
    limit,
    c_star,
    sample_count,
    seed,
    boundary_samples_per_edge,
    value_tol,
    decrease_tol,
):
    c_star = _validate_c_star(c_star)
    value_tol = nonnegative_finite(value_tol, "value_tol")
    decrease_tol = nonnegative_finite(decrease_tol, "decrease_tol")
    if isinstance(sample_count, bool) or not isinstance(sample_count, Integral) or sample_count < 1:
        raise ValueError("audit_sample_count must be a positive integer.")
    if (
        isinstance(boundary_samples_per_edge, bool)
        or not isinstance(boundary_samples_per_edge, Integral)
        or boundary_samples_per_edge < 3
    ):
        raise ValueError("boundary_samples_per_edge must be an integer >= 3.")
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise TypeError("audit_seed must be an integer.")

    rng = np.random.default_rng(int(seed))
    points = rng.uniform(-limit, limit, size=(int(sample_count), 2))
    V = np.asarray(candidate.value(points), dtype=float)
    G = np.asarray(decrease(candidate, system, points), dtype=float)
    if not np.all(np.isfinite(V)) or not np.all(np.isfinite(G)):
        raise ValueError("Candidate value/decrease returned non-finite audit values.")

    if c_star <= 0.0:
        inside = np.zeros(points.shape[0], dtype=bool)
    elif np.isinf(c_star):
        inside = np.ones(points.shape[0], dtype=bool)
    else:
        # Audit the full sampled sublevel, not a mask prefiltered by Lyapunov signs.
        inside = V < c_star

    bad_v_mask = inside & (V <= value_tol)
    bad_g_mask = inside & (G >= -decrease_tol)
    bad_union = bad_v_mask | bad_g_mask

    boundary = _boundary_points(limit, boundary_samples_per_edge)
    boundary_V = np.asarray(candidate.value(boundary), dtype=float)
    if not np.all(np.isfinite(boundary_V)):
        raise ValueError("Candidate value returned non-finite boundary values.")
    touches = bool(np.isinf(c_star) or (c_star > 0.0 and np.any(boundary_V < c_star)))
    sampled_sublevel_points = int(np.sum(inside))
    limited = touches
    enclosed = bool(
        c_star > 0.0 and not np.isinf(c_star) and not touches and sampled_sublevel_points > 0
    )
    n_bad = int(np.sum(bad_union))

    if c_star <= 0.0 or sampled_sublevel_points == 0:
        status = "no_admissible_region"
    elif n_bad:
        status = "audit_failed"
    elif limited:
        status = "search_box_limited"
    else:
        status = "sampled_enclosed"

    return AuditResult(
        kind="deterministic_uniform_random",
        region_definition="full_sampled_sublevel_V_lt_c",
        sample_count=int(sample_count),
        seed=int(seed),
        boundary_samples_per_edge=int(boundary_samples_per_edge),
        frozen_c_star=float(c_star),
        sampled_sublevel_points=sampled_sublevel_points,
        sampled_sublevel_fraction=sampled_sublevel_points / float(sample_count),
        bad_v_inside=int(np.sum(bad_v_mask)),
        bad_g_inside=int(np.sum(bad_g_mask)),
        bad_union_inside=n_bad,
        value_tolerance=value_tol,
        decrease_tolerance=decrease_tol,
        touches_search_boundary=touches,
        level_set_enclosed=enclosed,
        search_box_limited=limited,
        validation_status=status,
    )


def evaluate_fixed_level_set(
    candidate,
    system,
    *,
    c_star,
    limit=1.0,
    resolution=201,
    value_tol=1e-12,
    decrease_tol=1e-12,
):
    """Evaluate a frozen threshold on a regular grid without modifying it."""
    _validate_planar(candidate, system)
    system.assert_origin_equilibrium()
    return _fixed_grid_evaluation(
        candidate,
        system,
        limit=limit,
        resolution=resolution,
        c_star=_validate_c_star(c_star),
        value_tol=value_tol,
        decrease_tol=decrease_tol,
    )


def validate_coarse_to_fine(
    candidate,
    system,
    limit=1.0,
    resolutions=(21, 101, 201),
    *,
    level_set_safety_factor=0.98,
    audit_sample_count=100_000,
    audit_seed=20260825,
    boundary_samples_per_edge=2001,
    value_tol=1e-12,
    decrease_tol=1e-12,
):
    """Adapt c on refinement grids, then audit a frozen conservative threshold.

    ``resolutions`` are adaptive: sampled violations may reduce ``c``. For finite
    ``c`` a fixed 2% holdback is applied by default before the audit. This is a
    transparent numerical guard band, not a certified discretization-error bound.
    The final deterministic random audit never modifies the frozen threshold.
    """
    _validate_planar(candidate, system)
    system.assert_origin_equilibrium()
    value_tol = nonnegative_finite(value_tol, "value_tol")
    decrease_tol = nonnegative_finite(decrease_tol, "decrease_tol")
    factor = float(level_set_safety_factor)
    if not np.isfinite(factor) or not (0.0 < factor <= 1.0):
        raise ValueError("level_set_safety_factor must be finite and lie in (0, 1].")
    resolutions = _validate_resolutions(resolutions)
    # Validate the search box once up front, including finite/positive limit.
    rectangular_grid(limit, resolutions[0])

    local = local_diagnostics(candidate, system)
    if not local.valid:
        lg = f"{local.lambda_g_max:.3e}" if np.isfinite(local.lambda_g_max) else "not-computed"
        raise ValueError(
            "Candidate fails local Lyapunov conditions: "
            f"||f(0)||inf={local.equilibrium_residual_inf:.3e} "
            f"(tol {local.equilibrium_tolerance:.1e}), "
            f"|V(0)|={local.v0_abs:.3e}, ||grad V(0)||inf={local.grad_v0_inf:.3e}, "
            f"lambda_min(HV)={local.lambda_v_min:.3e}, lambda_max(HG)={lg}."
        )

    c_current = float("inf")
    levels = []
    for resolution in resolutions:
        _, _, _, points = rectangular_grid(limit, resolution)
        c_detected = estimate_c_star(
            candidate,
            system,
            points,
            value_tol=value_tol,
            decrease_tol=decrease_tol,
        )
        c_current = min(c_current, c_detected)
        ev = _fixed_grid_evaluation(
            candidate,
            system,
            limit=limit,
            resolution=resolution,
            c_star=c_current,
            value_tol=value_tol,
            decrease_tol=decrease_tol,
        )
        levels.append(
            ValidationLevel(
                resolution=resolution,
                c_star=c_current,
                retained_points=ev["retained_points"],
                total_nonzero=ev["total_nonzero"],
                retained_fraction=ev["retained_fraction"],
                bad_v_inside=ev["bad_v_inside"],
                bad_g_inside=ev["bad_g_inside"],
                bad_union_inside=ev["bad_union_inside"],
                value_tolerance=value_tol,
                decrease_tolerance=decrease_tol,
                touches_search_boundary=ev["touches_search_boundary"],
                level_set_enclosed=ev["level_set_enclosed"],
                search_box_limited=ev["search_box_limited"],
                validation_status=ev["validation_status"],
            )
        )

    refined_c = c_current
    reported_c = (
        refined_c if np.isinf(refined_c) or refined_c <= 0.0 else factor * refined_c
    )

    # Plot/report mask uses the frozen reported threshold on the finest refinement grid.
    final = _fixed_grid_evaluation(
        candidate,
        system,
        limit=limit,
        resolution=resolutions[-1],
        c_star=reported_c,
        value_tol=value_tol,
        decrease_tol=decrease_tol,
    )

    reported_grid = ValidationLevel(
        resolution=resolutions[-1],
        c_star=reported_c,
        retained_points=final["retained_points"],
        total_nonzero=final["total_nonzero"],
        retained_fraction=final["retained_fraction"],
        bad_v_inside=final["bad_v_inside"],
        bad_g_inside=final["bad_g_inside"],
        bad_union_inside=final["bad_union_inside"],
        value_tolerance=value_tol,
        decrease_tolerance=decrease_tol,
        touches_search_boundary=final["touches_search_boundary"],
        level_set_enclosed=final["level_set_enclosed"],
        search_box_limited=final["search_box_limited"],
        validation_status=final["validation_status"],
    )

    audit = _random_frozen_audit(
        candidate,
        system,
        limit=limit,
        c_star=reported_c,
        sample_count=audit_sample_count,
        seed=audit_seed,
        boundary_samples_per_edge=boundary_samples_per_edge,
        value_tol=value_tol,
        decrease_tol=decrease_tol,
    )

    return ValidationResult(
        levels=levels,
        reported_grid=reported_grid,
        audit=audit,
        local=local.to_dict(),
        refined_c_star=refined_c,
        reported_c_star=reported_c,
        level_set_safety_factor=factor,
        final_mask=final["mask"],
        final_V=final["V"],
        final_G=final["G"],
        final_points=final["points"],
        final_axes=final["axes"],
    )
