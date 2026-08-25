import numpy as np
import pytest

from lyapunov_stability.candidates import QuadraticLyapunov
from lyapunov_stability.systems import DynamicalSystem, tangent_continuous
from lyapunov_stability.validation import (
    evaluate_fixed_level_set,
    rectangular_grid,
    validate_coarse_to_fine,
)


def stable_linear():
    return DynamicalSystem(
        name="stable_linear",
        kind="continuous",
        dynamics=lambda x: -np.asarray(x, dtype=float),
        jacobian_origin=-np.eye(2),
    )


def test_coarse_to_fine_c_nonincreasing_and_frozen_audit():
    c = QuadraticLyapunov.from_parameters([0.0, 0.0, 0.0])
    v = validate_coarse_to_fine(
        c,
        tangent_continuous(),
        1.0,
        (21, 41, 61),
        audit_sample_count=5000,
        audit_seed=7,
        boundary_samples_per_edge=101,
    )
    cs = [x.c_star for x in v.levels]
    assert all(cs[i + 1] <= cs[i] for i in range(len(cs) - 1))
    assert v.audit.frozen_c_star == v.reported_c_star


def test_even_resolution_is_rejected_instead_of_approximating_origin():
    with pytest.raises(ValueError, match="odd integer"):
        rectangular_grid(1.0, 20)


def test_finite_level_set_touching_box_is_flagged():
    c = QuadraticLyapunov.from_parameters([0.0, 0.0, 0.0])
    ev = evaluate_fixed_level_set(c, stable_linear(), c_star=1.5, limit=1.0, resolution=101)
    assert ev["touches_search_boundary"]
    assert ev["search_box_limited"]
    assert not ev["level_set_enclosed"]


def test_violation_counts_are_not_tautological():
    c = QuadraticLyapunov.from_parameters([0.0, 0.0, 0.0])
    unstable = DynamicalSystem(
        name="unstable",
        kind="continuous",
        dynamics=lambda x: np.asarray(x, dtype=float),
        jacobian_origin=np.eye(2),
    )
    ev = evaluate_fixed_level_set(c, unstable, c_star=0.5, limit=1.0, resolution=101)
    assert ev["retained_points"] > 0
    assert ev["bad_g_inside"] > 0
    assert ev["bad_union_inside"] > 0


def test_frozen_random_audit_can_fail_without_readjusting_c():
    # The narrow positive-growth strip lies between the 201x201 grid nodes but is
    # detected by the deterministic random audit. The frozen c must remain infinite.
    def dynamics(x):
        x = np.asarray(x, dtype=float)
        coeff = -1.0 + 2.0 * np.exp(-((x[..., 0] - 0.005) / 0.0015) ** 2)
        return coeff[..., None] * x

    coeff0 = -1.0 + 2.0 * np.exp(-((0.0 - 0.005) / 0.0015) ** 2)
    system = DynamicalSystem(
        name="between_grid_violation",
        kind="continuous",
        dynamics=dynamics,
        jacobian_origin=coeff0 * np.eye(2),
    )
    c = QuadraticLyapunov.from_parameters([0.0, 0.0, 0.0])
    v = validate_coarse_to_fine(
        c,
        system,
        1.0,
        (21, 101, 201),
        level_set_safety_factor=1.0,
        audit_sample_count=100_000,
        audit_seed=123,
        boundary_samples_per_edge=101,
    )
    assert np.isinf(v.refined_c_star)
    assert np.isinf(v.reported_c_star)
    assert v.audit.validation_status == "audit_failed"
    assert v.audit.bad_g_inside > 0


def test_grid_rejects_invalid_limit_and_too_small_resolution():
    with pytest.raises(ValueError, match="strictly positive"):
        rectangular_grid(0.0, 21)
    with pytest.raises(ValueError, match="strictly positive"):
        rectangular_grid(float("nan"), 21)
    with pytest.raises(ValueError, match="odd integer"):
        rectangular_grid(1.0, 1)


def test_planar_validator_rejects_non_2d_system():
    system = DynamicalSystem(
        name="three_dimensional",
        kind="continuous",
        dynamics=lambda x: -np.asarray(x, dtype=float),
        jacobian_origin=-np.eye(3),
        state_dim=3,
    )
    candidate = QuadraticLyapunov.from_parameters([0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="state_dim == 2"):
        validate_coarse_to_fine(candidate, system, 1.0, (21,))


def test_coarse_to_fine_rechecks_equilibrium_precondition():
    # Construction succeeds while the closure represents f(0)=0; mutating the
    # closure afterwards verifies that public validation re-checks the precondition.
    offset = {"value": 0.0}

    def dynamics(x):
        x = np.asarray(x, dtype=float)
        return -x + np.array([offset["value"], 0.0])

    system = DynamicalSystem(
        name="stateful_equilibrium",
        kind="continuous",
        dynamics=dynamics,
        jacobian_origin=-np.eye(2),
    )
    offset["value"] = 1e-8
    candidate = QuadraticLyapunov.from_parameters([0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="not a valid equilibrium"):
        validate_coarse_to_fine(candidate, system, 1.0, (21,))


def test_validation_rejects_invalid_resolution_sequences_and_tolerances():
    c = QuadraticLyapunov.from_parameters([0.0, 0.0, 0.0])
    s = stable_linear()
    with pytest.raises(ValueError, match="strictly increasing"):
        validate_coarse_to_fine(c, s, resolutions=(21, 21))
    with pytest.raises(ValueError, match="odd integers"):
        validate_coarse_to_fine(c, s, resolutions=(21, 100, 201))
    with pytest.raises(TypeError, match="odd integers"):
        validate_coarse_to_fine(c, s, resolutions=(21, 101.0, 201))
    with pytest.raises(ValueError, match="finite and non-negative"):
        validate_coarse_to_fine(c, s, value_tol=-1.0)
    with pytest.raises(ValueError, match="finite and non-negative"):
        validate_coarse_to_fine(c, s, decrease_tol=float("nan"))


def test_fixed_level_set_rejects_nan_threshold():
    c = QuadraticLyapunov.from_parameters([0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="must not be NaN"):
        evaluate_fixed_level_set(c, stable_linear(), c_star=float("nan"))
