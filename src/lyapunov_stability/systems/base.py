from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Callable, Literal

import numpy as np

from .._checks import nonnegative_finite, positive_finite

Array = np.ndarray
DEFAULT_EQUILIBRIUM_TOLERANCE = 1e-12
DEFAULT_JACOBIAN_ATOL = 1e-7
DEFAULT_JACOBIAN_RTOL = 1e-5
DEFAULT_JACOBIAN_STEPS = (1e-4, 1e-5, 1e-6)


@dataclass(frozen=True)
class DynamicalSystem:
    name: str
    kind: Literal["continuous", "discrete"]
    dynamics: Callable[[Array], Array]
    jacobian_origin: Array
    state_dim: int = 2
    equilibrium_tolerance: float = DEFAULT_EQUILIBRIUM_TOLERANCE
    jacobian_atol: float = DEFAULT_JACOBIAN_ATOL
    jacobian_rtol: float = DEFAULT_JACOBIAN_RTOL
    jacobian_steps: tuple[float, ...] = DEFAULT_JACOBIAN_STEPS

    def __post_init__(self):
        if self.kind not in {"continuous", "discrete"}:
            raise ValueError("kind must be 'continuous' or 'discrete'.")
        if isinstance(self.state_dim, bool) or not isinstance(self.state_dim, Integral):
            raise TypeError("state_dim must be a positive integer.")
        if int(self.state_dim) < 1:
            raise ValueError("state_dim must be a positive integer.")
        object.__setattr__(self, "state_dim", int(self.state_dim))
        object.__setattr__(
            self,
            "equilibrium_tolerance",
            nonnegative_finite(self.equilibrium_tolerance, "equilibrium_tolerance"),
        )
        object.__setattr__(
            self,
            "jacobian_atol",
            nonnegative_finite(self.jacobian_atol, "jacobian_atol"),
        )
        object.__setattr__(
            self,
            "jacobian_rtol",
            nonnegative_finite(self.jacobian_rtol, "jacobian_rtol"),
        )
        steps = tuple(positive_finite(step, "jacobian step") for step in self.jacobian_steps)
        if not steps:
            raise ValueError("jacobian_steps must contain at least one positive finite step.")
        object.__setattr__(self, "jacobian_steps", steps)

        J = np.array(self.jacobian_origin, dtype=float, copy=True)
        if J.shape != (self.state_dim, self.state_dim):
            raise ValueError(
                f"jacobian_origin must have shape ({self.state_dim}, {self.state_dim})."
            )
        if not np.all(np.isfinite(J)):
            raise ValueError("jacobian_origin must contain only finite values.")
        J.setflags(write=False)
        object.__setattr__(self, "jacobian_origin", J)

        # The maintained local Lyapunov formulas are centered at the origin and
        # use the supplied Jacobian. Both assumptions receive numerical sanity
        # checks at construction time and are re-checked by local analysis.
        self.assert_origin_equilibrium()
        self.assert_jacobian_consistent()

    def evaluate(self, x: Array) -> Array:
        x = np.asarray(x, dtype=float)
        if x.ndim == 0 or x.shape[-1] != self.state_dim:
            raise ValueError(
                f"Expected state vectors with last dimension {self.state_dim}, received {x.shape}."
            )
        if not np.all(np.isfinite(x)):
            raise ValueError("State inputs must contain only finite values.")
        y = np.asarray(self.dynamics(x), dtype=float)
        if y.shape != x.shape:
            raise ValueError(f"Dynamics returned shape {y.shape}; expected {x.shape}.")
        if not np.all(np.isfinite(y)):
            raise ValueError("Dynamics returned non-finite values.")
        return y

    def jacobian_at_origin(self) -> Array:
        J = np.asarray(self.jacobian_origin, dtype=float).copy()
        if not np.all(np.isfinite(J)):
            raise ValueError("jacobian_origin must contain only finite values.")
        return J

    def equilibrium_residual_inf(self) -> float:
        origin = np.zeros(self.state_dim, dtype=float)
        f0 = self.evaluate(origin)
        if f0.shape != (self.state_dim,):
            raise ValueError(
                "Dynamics evaluated at the origin must return one state vector with "
                f"shape ({self.state_dim},); received {f0.shape}."
            )
        return float(np.max(np.abs(f0)))

    def equilibrium_diagnostics(self) -> dict:
        residual = self.equilibrium_residual_inf()
        return {
            "equilibrium_residual_inf": residual,
            "equilibrium_tolerance": self.equilibrium_tolerance,
            "equilibrium_valid": bool(residual <= self.equilibrium_tolerance),
        }

    def assert_origin_equilibrium(self) -> dict:
        diagnostics = self.equilibrium_diagnostics()
        if not diagnostics["equilibrium_valid"]:
            raise ValueError(
                "The origin is not a valid equilibrium for this analysis: "
                f"||f(0)||_inf={diagnostics['equilibrium_residual_inf']:.3e} exceeds "
                f"equilibrium_tolerance={diagnostics['equilibrium_tolerance']:.3e}."
            )
        return diagnostics

    def jacobian_consistency_diagnostics(self) -> dict:
        """Numerically sanity-check the supplied Jacobian against ``dynamics``.

        ``jacobian_origin`` remains an analytical/trusted model input; finite
        differences are only a multi-scale consistency check, not a formal proof
        that the supplied derivative is exact. All perturbations are evaluated in
        one vectorized dynamics call to keep this check cheap inside optimization.
        """
        supplied = self.jacobian_at_origin()
        perturbations = []
        for step in self.jacobian_steps:
            for column in range(self.state_dim):
                direction = np.zeros(self.state_dim, dtype=float)
                direction[column] = step
                perturbations.extend((direction.copy(), -direction.copy()))
        values = self.evaluate(np.asarray(perturbations, dtype=float))

        rows = []
        offset = 0
        for step in self.jacobian_steps:
            numerical = np.empty((self.state_dim, self.state_dim), dtype=float)
            for column in range(self.state_dim):
                plus = values[offset]
                minus = values[offset + 1]
                offset += 2
                numerical[:, column] = (plus - minus) / (2.0 * step)
            residual = float(np.max(np.abs(numerical - supplied)))
            scale = max(
                1.0,
                float(np.max(np.abs(supplied))),
                float(np.max(np.abs(numerical))),
            )
            tolerance = float(self.jacobian_atol + self.jacobian_rtol * scale)
            rows.append(
                {
                    "step": float(step),
                    "residual_inf": residual,
                    "tolerance": tolerance,
                    "valid": bool(residual <= tolerance),
                }
            )

        best = min(
            rows,
            key=lambda row: row["residual_inf"]
            / max(row["tolerance"], np.finfo(float).tiny),
        )
        pass_count = sum(row["valid"] for row in rows)
        required_passes = min(2, len(rows))
        valid = pass_count >= required_passes
        return {
            "jacobian_residual_inf": best["residual_inf"],
            "jacobian_tolerance": best["tolerance"],
            "jacobian_best_step": best["step"],
            "jacobian_valid": bool(valid),
            "jacobian_check_steps": list(self.jacobian_steps),
            "jacobian_scale_diagnostics": rows,
            "jacobian_pass_count": int(pass_count),
            "jacobian_required_passes": int(required_passes),
        }

    def assert_jacobian_consistent(self) -> dict:
        diagnostics = self.jacobian_consistency_diagnostics()
        if not diagnostics["jacobian_valid"]:
            raise ValueError(
                "jacobian_origin is numerically inconsistent with dynamics near the origin: "
                f"best ||J_fd-J||_inf={diagnostics['jacobian_residual_inf']:.3e}; "
                f"only {diagnostics['jacobian_pass_count']}/"
                f"{len(diagnostics['jacobian_check_steps'])} scales passed, while "
                f"{diagnostics['jacobian_required_passes']} are required."
            )
        return diagnostics
