import numpy as np

from lyapunov_stability import QuadraticLyapunov
from lyapunov_stability.stability import (
    decrease,
    estimate_c_star,
    local_diagnostics,
    local_hessian_G,
    sampled_search_score,
)
from lyapunov_stability.systems import DynamicalSystem, ncta_discrete_example3, tangent_continuous
from lyapunov_stability.validation import rectangular_grid


def linear_system(sign=-1.0):
    return DynamicalSystem(
        name="linear",
        kind="continuous",
        dynamics=lambda x: sign * np.asarray(x, dtype=float),
        jacobian_origin=sign * np.eye(2),
    )


def test_discrete_decrease_definition():
    c = QuadraticLyapunov.from_parameters([0.0, 0.2, 0.1])
    s = ncta_discrete_example3()
    x = np.array([[0.2, -0.1], [0.4, 0.3]])
    assert np.allclose(decrease(c, s, x), c.value(s.evaluate(x)) - c.value(x))


def test_hessian_formulas():
    c = QuadraticLyapunov.from_parameters([0.0, 0.2, 0.1])
    H = c.hessian_at_origin()
    sc = tangent_continuous()
    J = sc.jacobian_at_origin()
    assert np.allclose(local_hessian_G(c, sc), J.T @ H + H @ J)
    sd = ncta_discrete_example3()
    J = sd.jacobian_at_origin()
    assert np.allclose(local_hessian_G(c, sd), J.T @ H @ J - H)


def test_estimate_c_star_cases_and_origin_tolerance():
    q = QuadraticLyapunov.from_parameters([0.0, 0.0, 0.0])
    points = np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]])

    # Origin has V=G=0 but is excluded from strict non-origin checks.
    assert np.isinf(estimate_c_star(q, linear_system(-1.0), points))

    # With G>=0 away from the origin, c* is the smallest positive V at a bad point.
    assert np.isclose(estimate_c_star(q, linear_system(+1.0), points), 0.25)

    class NegativeCandidate:
        state_dim = 2

        def value(self, x):
            x = np.asarray(x, dtype=float)
            return -np.sum(x * x, axis=-1)

        def gradient(self, x):
            return -2.0 * np.asarray(x, dtype=float)

        def hessian_at_origin(self):
            return -2.0 * np.eye(2)

    assert estimate_c_star(NegativeCandidate(), linear_system(-1.0), points) == 0.0


def test_local_invalid_candidate_is_rejected_even_when_coarse_signs_look_good():
    class LocallyInvalidCandidate:
        state_dim = 2
        eps = 1e-3

        def value(self, x):
            x = np.asarray(x, dtype=float)
            r2 = np.sum(x * x, axis=-1)
            return r2 * r2 - self.eps * r2

        def gradient(self, x):
            x = np.asarray(x, dtype=float)
            r2 = np.sum(x * x, axis=-1, keepdims=True)
            return (4.0 * r2 - 2.0 * self.eps) * x

        def hessian_at_origin(self):
            return -2.0 * self.eps * np.eye(2)

    candidate = LocallyInvalidCandidate()
    system = linear_system(-1.0)
    _, _, _, points = rectangular_grid(1.0, 21)
    nonzero = np.linalg.norm(points, axis=1) > 1e-14
    V = candidate.value(points)
    G = decrease(candidate, system, points)
    assert np.all(V[nonzero] > 0.0)
    assert np.all(G[nonzero] < 0.0)

    local = local_diagnostics(candidate, system)
    assert not local.valid
    score = sampled_search_score(candidate, system, points, method=1)
    assert score.cost > 0.0


def test_local_hessian_G_matches_direct_torch_autodiff_continuous_and_discrete():
    import torch
    from torch.func import grad as torch_grad
    from torch.func import hessian as torch_hessian

    from lyapunov_stability.candidates import NeuralLyapunov

    dtype = torch.float64
    rng = np.random.default_rng(2026)
    for _ in range(3):
        candidate = NeuralLyapunov.from_parameters(rng.normal(size=48), 12, 2)
        module = candidate.to_torch()
        origin = torch.zeros(2, dtype=dtype)

        def continuous_g(x):
            f = torch.stack((-torch.tan(x[0]) + x[1] ** 2, -x[1] + x[0]))
            return torch.dot(torch_grad(module.value_single)(x), f)

        direct_continuous = torch_hessian(continuous_g)(origin).detach().cpu().numpy()
        assert np.allclose(
            direct_continuous,
            local_hessian_G(candidate, tangent_continuous()),
            atol=1e-10,
            rtol=1e-10,
        )

        def discrete_map(x):
            radius_term = 1.0 - x[0] ** 2 - x[1] ** 2
            return torch.stack(
                (
                    -0.125 * x[1] - 0.125 * radius_term * x[0],
                    0.125 * x[0] - 0.125 * radius_term * x[1],
                )
            )

        def discrete_g(x):
            return module.value_single(discrete_map(x)) - module.value_single(x)

        direct_discrete = torch_hessian(discrete_g)(origin).detach().cpu().numpy()
        assert np.allclose(
            direct_discrete,
            local_hessian_G(candidate, ncta_discrete_example3()),
            atol=1e-10,
            rtol=1e-10,
        )


def test_local_hessian_G_requires_zero_candidate_gradient():
    class ShiftedQuadratic:
        state_dim = 2

        def value(self, x):
            x = np.asarray(x, dtype=float)
            return np.sum(x * x, axis=-1) + x[..., 0]

        def gradient(self, x):
            x = np.asarray(x, dtype=float)
            out = 2.0 * x
            out[..., 0] += 1.0
            return out

        def hessian_at_origin(self):
            return 2.0 * np.eye(2)

    import pytest

    with pytest.raises(ValueError, match=r"grad V\(0\)=0"):
        local_hessian_G(ShiftedQuadratic(), tangent_continuous())


def test_sampled_search_score_rechecks_equilibrium_precondition():
    offset = {"value": 0.0}

    def dynamics(x):
        x = np.asarray(x, dtype=float)
        return -x + np.array([offset["value"], 0.0])

    system = DynamicalSystem(
        name="stateful_false_equilibrium",
        kind="continuous",
        dynamics=dynamics,
        jacobian_origin=-np.eye(2),
    )
    offset["value"] = 1e-8
    candidate = QuadraticLyapunov.from_parameters([0.0, 0.0, 0.0])
    _, _, _, points = rectangular_grid(1.0, 21)

    import pytest

    with pytest.raises(ValueError, match="not a valid equilibrium"):
        sampled_search_score(candidate, system, points, method=1)
    with pytest.raises(ValueError, match=r"f\(0\)=0"):
        local_hessian_G(candidate, system)
