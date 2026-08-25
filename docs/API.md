# Minimal API

The minimal public API is intentionally small. The reference experiment helpers live in `lyapunov_stability.experiments` and power the CLI/committed benchmarks, but they are not re-exported as part of the minimal top-level API stability surface.

```python
from lyapunov_stability.candidates import NeuralLyapunov, QuadraticLyapunov
from lyapunov_stability.systems import tangent_continuous, ncta_discrete_example3
from lyapunov_stability.stability import decrease, sampled_search_score
from lyapunov_stability.validation import rectangular_grid, validate_coarse_to_fine
from lyapunov_stability.optimization import genetic_algorithm, particle_swarm
```

## Candidates

`QuadraticLyapunov.from_parameters(theta)` maps three real parameters to a positive-definite **2-D** matrix through `P = L L^T`.

`NeuralLyapunov.from_parameters(theta, hidden_dim=12, state_dim=2)` can construct a tanh candidate for a configurable state dimension. `to_torch()` returns the corresponding PyTorch `nn.Module`.

The current regular-grid validation, connected-component and plotting pipeline is deliberately restricted to `state_dim == 2`; it rejects incompatible dimensions explicitly.

## Systems

A `DynamicalSystem` is tagged `continuous` or `discrete`, validates its state dimension, finite Jacobian and finite dynamics, explicitly checks that the origin is an equilibrium with `||f(0)||_inf <= 1e-12` by default, and performs a deterministic central-finite-difference consistency check of the supplied `jacobian_origin` at three default scales. At least two scales must pass, and per-scale residuals are exposed in the diagnostics. The Jacobian remains an analytical/trusted model input; the finite-difference test is a sanity check rather than a formal derivative certificate. Public local-analysis/validation functions re-check that precondition.

## Validation

```python
validation = validate_coarse_to_fine(
    candidate,
    system,
    limit=1.0,
    resolutions=(21, 101, 201),
)

print(validation.reported_grid.retained_fraction)
print(validation.validation_status)
print(validation.audit.bad_union_inside)
```

`validation.levels` contains adaptive-grid diagnostics **before** the finite-threshold holdback. `validation.reported_grid` evaluates the frozen post-safety-factor threshold on the final grid. `validation.audit` is the independent frozen random/boundary audit and does not modify `c`.

Regular-grid resolutions must be odd integers >= 3 so the origin is an actual grid node.

Interpret all statuses according to `docs/SCIENTIFIC_SCOPE.md`.
