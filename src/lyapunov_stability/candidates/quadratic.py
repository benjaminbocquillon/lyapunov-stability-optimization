from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QuadraticLyapunov:
    P: np.ndarray

    @property
    def state_dim(self):
        return 2

    @classmethod
    def from_parameters(cls, theta):
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (3,):
            raise ValueError("QuadraticLyapunov expects 3 parameters in 2D.")
        # Positive definite by construction: P = L L^T.
        L = np.array([[np.exp(theta[0]), 0.0], [theta[1], np.exp(theta[2])]])
        return cls(P=L @ L.T)

    def value(self, x):
        x = np.asarray(x, dtype=float)
        return np.einsum("...i,ij,...j->...", x, self.P, x)

    def gradient(self, x):
        x = np.asarray(x, dtype=float)
        return 2.0 * x @ self.P

    def hessian_at_origin(self):
        return 2.0 * self.P
