from __future__ import annotations

import numpy as np

from ._checks import validate_bounds, validate_pso_parameters
from .ga import OptimizationResult


def particle_swarm(
    objective,
    bounds,
    seed=0,
    swarm_size=80,
    iterations=55,
    inertia=0.72,
    cognitive=1.45,
    social=1.45,
):
    bounds, lo, hi = validate_bounds(bounds)
    swarm_size, iterations, inertia, cognitive, social = validate_pso_parameters(
        swarm_size, iterations, inertia, cognitive, social
    )
    rng = np.random.default_rng(seed)
    dim = len(bounds)
    x = rng.uniform(lo, hi, size=(swarm_size, dim))
    v = rng.uniform(-0.05, 0.05, size=(swarm_size, dim)) * (hi - lo)
    f = np.array([objective(p) for p in x], dtype=float)
    evals = swarm_size
    finite = np.isfinite(f)
    safe_f = np.where(finite, f, np.inf)
    pbest, pbest_f = x.copy(), safe_f.copy()
    gidx = int(np.argmin(pbest_f))
    gbest, gbest_f = x[gidx].copy(), float(pbest_f[gidx])
    history = [gbest_f]

    for _ in range(iterations):
        r1 = rng.random((swarm_size, dim))
        r2 = rng.random((swarm_size, dim))
        v = inertia * v + cognitive * r1 * (pbest - x) + social * r2 * (gbest - x)
        vmax = 0.25 * (hi - lo)
        v = np.clip(v, -vmax, vmax)
        x = np.clip(x + v, lo, hi)
        f = np.array([objective(p) for p in x], dtype=float)
        evals += swarm_size
        safe_f = np.where(np.isfinite(f), f, np.inf)
        improved = safe_f < pbest_f
        pbest[improved], pbest_f[improved] = x[improved], safe_f[improved]
        idx = int(np.argmin(pbest_f))
        if pbest_f[idx] < gbest_f:
            gbest, gbest_f = pbest[idx].copy(), float(pbest_f[idx])
        history.append(gbest_f)

    success = bool(np.isfinite(gbest_f))
    message = (
        "Completed the configured PSO evaluation budget with a finite best objective."
        if success
        else "PSO did not produce a finite objective value."
    )
    return OptimizationResult(gbest, gbest_f, history, evals, success, message)
