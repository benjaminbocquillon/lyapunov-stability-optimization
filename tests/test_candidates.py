import numpy as np
import torch

from lyapunov_stability.candidates import NeuralLyapunov, QuadraticLyapunov


def test_quadratic_positive_definite_and_origin():
    q = QuadraticLyapunov.from_parameters([0.1, -0.3, 0.2])
    assert q.state_dim == 2
    assert np.min(np.linalg.eigvalsh(q.P)) > 0
    assert q.value(np.zeros(2)) == 0
    assert np.allclose(q.gradient(np.zeros(2)), 0.0)


def test_neural_origin_constraints():
    rng = np.random.default_rng(1)
    c = NeuralLyapunov.from_parameters(rng.normal(size=48), 12, 2)
    assert c.state_dim == 2
    assert abs(c.value(np.zeros(2))) < 1e-12
    assert np.max(np.abs(c.gradient(np.zeros(2)))) < 1e-10


def test_torch_matches_analytic_value_gradient_and_hessian_multiple_cases():
    rng = np.random.default_rng(2)
    for _ in range(3):
        c = NeuralLyapunov.from_parameters(rng.normal(size=48), 12, 2)
        module = c.to_torch()
        # Fixed coefficients are buffers: this module is not trained by backpropagation.
        assert list(module.parameters()) == []
        for x in rng.normal(size=(3, 2)) * 0.3:
            torch_value = float(module(x).detach().cpu())
            assert abs(float(c.value(x)) - torch_value) < 1e-10
            assert np.max(np.abs(c.gradient(x) - c.gradient_autodiff(x))) < 1e-10
        assert (
            np.max(
                np.abs(
                    c.hessian_at_origin()
                    - c.hessian_autodiff(np.zeros(2))
                )
            )
            < 1e-10
        )


def test_neural_candidate_does_not_alias_input_parameters():
    theta = np.linspace(-1.0, 1.0, 48)
    c = NeuralLyapunov.from_parameters(theta, 12, 2)
    before_value = float(c.value(np.array([0.2, -0.1])))
    before_grad0 = c.gradient(np.zeros(2)).copy()
    theta[:] = 99.0
    assert float(c.value(np.array([0.2, -0.1]))) == before_value
    assert np.allclose(c.gradient(np.zeros(2)), before_grad0)
    assert not c.W.flags.writeable
    assert not c.H.flags.writeable
    assert not c.A.flags.writeable


def test_torch_module_coerces_input_to_buffer_dtype_and_device():
    rng = np.random.default_rng(7)
    candidate = NeuralLyapunov.from_parameters(rng.normal(size=48), 12, 2)
    module = candidate.to_torch().to("cpu")
    x = torch.tensor([0.1, -0.2], dtype=torch.float32)
    y = module(x)
    assert y.dtype == module.W.dtype
    assert y.device == module.W.device
    rounded_input = x.detach().cpu().numpy().astype(float)
    np_value = float(candidate.value(rounded_input))
    assert abs(float(y.detach().cpu()) - np_value) < 1e-10
