import numpy as np

from lyapunov_stability.candidates import QuadraticLyapunov
from lyapunov_stability.stability import local_conditions_hold
from lyapunov_stability.systems import DynamicalSystem, tangent_continuous


def test_local_conditions_hold_detects_stable_and_unstable():
    good = QuadraticLyapunov.from_parameters([0.0, 0.0, 0.0])
    assert local_conditions_hold(good, tangent_continuous())
    unstable = DynamicalSystem(
        name="unstable",
        kind="continuous",
        dynamics=lambda x: np.asarray(x, dtype=float),
        jacobian_origin=np.eye(2),
    )
    assert not local_conditions_hold(good, unstable)
