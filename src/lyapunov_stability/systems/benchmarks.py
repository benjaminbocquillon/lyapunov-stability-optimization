from __future__ import annotations

import numpy as np

from .base import DynamicalSystem


def tangent_continuous() -> DynamicalSystem:
    # Public source: Bocquillon et al., NCTA/IJCCI 2020, Section 5.2,
    # proceedings p. 476 (continuous Example 1).
    def f(x):
        x = np.asarray(x, dtype=float)
        y = np.empty_like(x)
        y[..., 0] = -np.tan(x[..., 0]) + x[..., 1] ** 2
        y[..., 1] = -x[..., 1] + x[..., 0]
        return y

    return DynamicalSystem(
        name="tangent_continuous",
        kind="continuous",
        dynamics=f,
        jacobian_origin=np.array([[-1.0, 0.0], [1.0, -1.0]]),
    )


def damped_pendulum() -> DynamicalSystem:
    # Public source: Bocquillon PhD thesis (2024), Section 4.2.1.1, p. 132.
    def f(x):
        x = np.asarray(x, dtype=float)
        y = np.empty_like(x)
        y[..., 0] = x[..., 1]
        y[..., 1] = -np.sin(x[..., 0]) - x[..., 1]
        return y

    return DynamicalSystem(
        name="damped_pendulum",
        kind="continuous",
        dynamics=f,
        jacobian_origin=np.array([[0.0, 1.0], [-1.0, -1.0]]),
    )


def difficult_nonlinear() -> DynamicalSystem:
    # Public source: Bocquillon PhD thesis (2024), Section 4.3.1.2, p. 146;
    # the thesis attributes this theoretical benchmark to Najafi et al. (2016).
    def f(x):
        x = np.asarray(x, dtype=float)
        y = np.empty_like(x)
        x1, x2 = x[..., 0], x[..., 1]
        y[..., 0] = -x1 + x2 + 0.5 * (np.exp(x1) - 1.0)
        y[..., 1] = -x1 - x2 + x1 * x2 + x1 * np.cos(x1)
        return y

    return DynamicalSystem(
        name="difficult_nonlinear",
        kind="continuous",
        dynamics=f,
        jacobian_origin=np.array([[-0.5, 1.0], [0.0, -1.0]]),
    )


def ncta_discrete_example2() -> DynamicalSystem:
    # Public source: Bocquillon et al., NCTA/IJCCI 2020, Section 5.3,
    # proceedings p. 476 (discrete Example 2).
    def f(x):
        x = np.asarray(x, dtype=float)
        y = np.empty_like(x)
        xx, yy = x[..., 0], x[..., 1]
        y[..., 0] = 0.5 * xx + xx**2 - yy**2
        y[..., 1] = -0.5 * yy + xx * yy
        return y

    return DynamicalSystem(
        name="ncta_discrete_example2",
        kind="discrete",
        dynamics=f,
        jacobian_origin=np.array([[0.5, 0.0], [0.0, -0.5]]),
    )


def ncta_discrete_example3() -> DynamicalSystem:
    # Public source: Bocquillon et al., NCTA/IJCCI 2020, Section 5.3,
    # proceedings p. 477 (discrete Example 3).
    def f(x):
        x = np.asarray(x, dtype=float)
        y = np.empty_like(x)
        xx, yy = x[..., 0], x[..., 1]
        radius_term = 1.0 - xx**2 - yy**2
        y[..., 0] = -0.125 * yy - 0.125 * radius_term * xx
        y[..., 1] = 0.125 * xx - 0.125 * radius_term * yy
        return y

    return DynamicalSystem(
        name="ncta_discrete_example3",
        kind="discrete",
        dynamics=f,
        jacobian_origin=np.array([[-0.125, -0.125], [0.125, -0.125]]),
    )
