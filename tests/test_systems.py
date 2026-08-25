import numpy as np

from lyapunov_stability.systems import (
    damped_pendulum,
    difficult_nonlinear,
    ncta_discrete_example2,
    ncta_discrete_example3,
    tangent_continuous,
)


def finite_jac(sys, eps=1e-7):
    J = np.zeros((2, 2))
    for j in range(2):
        e = np.zeros(2)
        e[j] = eps
        J[:, j] = (sys.evaluate(e) - sys.evaluate(-e)) / (2 * eps)
    return J


def test_all_bundled_equilibria_and_jacobians():
    systems = (
        tangent_continuous(),
        damped_pendulum(),
        difficult_nonlinear(),
        ncta_discrete_example2(),
        ncta_discrete_example3(),
    )
    for sys in systems:
        assert np.linalg.norm(sys.evaluate(np.zeros(2))) < 1e-14
        assert np.max(np.abs(finite_jac(sys) - sys.jacobian_at_origin())) < 1e-6


def test_ncta_discrete_example2_linearization_is_schur_stable():
    s = ncta_discrete_example2()
    assert s.kind == "discrete"
    assert np.max(np.abs(np.linalg.eigvals(s.jacobian_at_origin()))) < 1.0


def test_continuous_false_origin_equilibrium_is_rejected():
    import pytest

    from lyapunov_stability.systems import DynamicalSystem

    with pytest.raises(ValueError, match="not a valid equilibrium"):
        DynamicalSystem(
            name="shifted_continuous",
            kind="continuous",
            dynamics=lambda x: -np.asarray(x, dtype=float) + np.array([1e-8, 0.0]),
            jacobian_origin=-np.eye(2),
        )


def test_discrete_false_origin_equilibrium_is_rejected():
    import pytest

    from lyapunov_stability.systems import DynamicalSystem

    with pytest.raises(ValueError, match="not a valid equilibrium"):
        DynamicalSystem(
            name="shifted_discrete",
            kind="discrete",
            dynamics=lambda x: 0.5 * np.asarray(x, dtype=float) + np.array([0.0, 1e-8]),
            jacobian_origin=0.5 * np.eye(2),
        )


def test_dynamics_nonfinite_output_is_rejected():
    import pytest

    from lyapunov_stability.systems import DynamicalSystem

    with pytest.raises(ValueError, match="non-finite"):
        DynamicalSystem(
            name="nan_system",
            kind="continuous",
            dynamics=lambda x: np.full_like(np.asarray(x, dtype=float), np.nan),
            jacobian_origin=-np.eye(2),
        )


def test_inconsistent_user_supplied_jacobian_is_rejected():
    import pytest

    from lyapunov_stability.systems import DynamicalSystem

    with pytest.raises(ValueError, match="numerically inconsistent"):
        DynamicalSystem(
            name="wrong_jacobian",
            kind="continuous",
            dynamics=lambda x: -np.asarray(x, dtype=float),
            jacobian_origin=np.eye(2),
        )


def test_bundled_jacobian_consistency_diagnostics_pass():
    systems = (
        tangent_continuous(),
        damped_pendulum(),
        difficult_nonlinear(),
        ncta_discrete_example2(),
        ncta_discrete_example3(),
    )
    for system in systems:
        diagnostics = system.jacobian_consistency_diagnostics()
        assert diagnostics["jacobian_valid"]
        assert diagnostics["jacobian_pass_count"] >= diagnostics["jacobian_required_passes"]
        assert len(diagnostics["jacobian_scale_diagnostics"]) == len(system.jacobian_steps)
        assert sum(row["valid"] for row in diagnostics["jacobian_scale_diagnostics"]) == 3


def test_single_accidental_jacobian_scale_match_is_not_enough():
    import pytest

    from lyapunov_stability.systems import DynamicalSystem

    # For f(x)=-x+1e6*x^3, the central difference at h=1e-4 is -0.99,
    # but the smaller steps approach the true derivative -1. A supplied
    # Jacobian of -0.99 therefore matches only one of the three scales.
    def dynamics(x):
        x = np.asarray(x, dtype=float)
        return -x + 1e6 * x**3

    with pytest.raises(ValueError, match="scales passed"):
        DynamicalSystem(
            name="single_scale_coincidence",
            kind="continuous",
            dynamics=dynamics,
            jacobian_origin=np.array([[-0.99]]),
            state_dim=1,
        )
