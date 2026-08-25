from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.func import grad as torch_grad
from torch.func import hessian as torch_hessian

DTYPE = torch.float64


def _project_output_weights(W: np.ndarray, H: np.ndarray, A_raw: np.ndarray) -> np.ndarray:
    # grad V(0) = C @ A. Orthogonally project A onto null(C).
    sech2 = 1.0 - np.tanh(H) ** 2
    C = (W * sech2[:, None]).T  # (n, K)
    gram = C @ C.T
    correction = C.T @ (np.linalg.pinv(gram, rcond=1e-12) @ (C @ A_raw))
    return A_raw - correction


class TorchNeuralLyapunov(nn.Module):
    """One-hidden-layer tanh Lyapunov candidate used by the reimplementation."""

    def __init__(self, W, H, A):
        super().__init__()
        # torch.tensor intentionally copies the NumPy storage: the Torch module
        # must not alias a caller-owned array or the immutable NumPy candidate.
        self.register_buffer("W", torch.tensor(W, dtype=DTYPE))
        self.register_buffer("H", torch.tensor(H, dtype=DTYPE))
        self.register_buffer("A", torch.tensor(A, dtype=DTYPE))
        beta = -torch.dot(self.A, torch.tanh(self.H))
        self.register_buffer("beta", beta)

    def _as_input_tensor(self, x):
        return torch.as_tensor(x, dtype=self.W.dtype, device=self.W.device)

    def forward(self, x):
        x = self._as_input_tensor(x)
        return torch.tanh(x @ self.W.T + self.H) @ self.A + self.beta

    def value_single(self, x):
        return self.forward(x)

    def gradient_autodiff(self, x):
        x = self._as_input_tensor(x)
        return torch_grad(self.value_single)(x)

    def hessian_autodiff(self, x):
        x = self._as_input_tensor(x)
        return torch_hessian(self.value_single)(x)


@dataclass(frozen=True)
class NeuralLyapunov:
    W: np.ndarray
    H: np.ndarray
    A: np.ndarray

    def __post_init__(self):
        W = np.array(self.W, dtype=float, copy=True)
        H = np.array(self.H, dtype=float, copy=True)
        A = np.array(self.A, dtype=float, copy=True)
        if W.ndim != 2:
            raise ValueError("W must be a 2-D array with shape (hidden_dim, state_dim).")
        hidden_dim, state_dim = W.shape
        if hidden_dim < 1 or state_dim < 1:
            raise ValueError("W must have positive hidden and state dimensions.")
        if H.shape != (hidden_dim,) or A.shape != (hidden_dim,):
            raise ValueError("H and A must each have shape (hidden_dim,).")
        if not (np.all(np.isfinite(W)) and np.all(np.isfinite(H)) and np.all(np.isfinite(A))):
            raise ValueError("Neural candidate parameters must be finite.")
        W.setflags(write=False)
        H.setflags(write=False)
        A.setflags(write=False)
        object.__setattr__(self, "W", W)
        object.__setattr__(self, "H", H)
        object.__setattr__(self, "A", A)

    @classmethod
    def from_parameters(cls, theta, hidden_dim=12, state_dim=2):
        # Copy before slicing so W/H cannot remain views into caller-owned theta.
        theta = np.array(theta, dtype=float, copy=True).reshape(-1)
        expected = hidden_dim * (state_dim + 2)
        if theta.size != expected:
            raise ValueError(f"Expected {expected} parameters, received {theta.size}.")
        if not np.all(np.isfinite(theta)):
            raise ValueError("Neural candidate parameters must be finite.")

        p = 0
        stop = p + hidden_dim * state_dim
        W = theta[p:stop].reshape(hidden_dim, state_dim)
        p = stop
        H = theta[p : p + hidden_dim]
        p += hidden_dim
        A_raw = theta[p : p + hidden_dim]
        A = _project_output_weights(W, H, A_raw)
        return cls(W=W, H=H, A=A)

    @property
    def state_dim(self):
        return int(self.W.shape[1])

    @property
    def beta(self):
        return -float(self.A @ np.tanh(self.H))

    def to_torch(self):
        return TorchNeuralLyapunov(self.W, self.H, self.A)

    def value(self, x):
        # Fast vectorized path used inside derivative-free optimization.
        x = np.asarray(x, dtype=float)
        return np.tanh(x @ self.W.T + self.H) @ self.A + self.beta

    def gradient(self, x):
        x = np.asarray(x, dtype=float)
        z = x @ self.W.T + self.H
        sech2 = 1.0 - np.tanh(z) ** 2
        return (sech2 * self.A) @ self.W

    def hessian_at_origin(self):
        t = np.tanh(self.H)
        second = -2.0 * t * (1.0 - t**2)
        coeff = self.A * second
        return np.einsum("q,qi,qj->ij", coeff, self.W, self.W)

    def gradient_autodiff(self, x):
        return self.to_torch().gradient_autodiff(x).detach().cpu().numpy()

    def hessian_autodiff(self, x):
        return self.to_torch().hessian_autodiff(x).detach().cpu().numpy()
