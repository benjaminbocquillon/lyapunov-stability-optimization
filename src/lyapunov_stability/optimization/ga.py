from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._checks import validate_bounds, validate_ga_parameters


@dataclass
class OptimizationResult:
    x: np.ndarray
    fun: float
    history: list[float]
    evaluations: int
    success: bool
    message: str


def genetic_algorithm(
    objective,
    bounds,
    seed=0,
    population_size=80,
    generations=40,
    elite_fraction=0.15,
    crossover_rate=0.8,
    mutation_scale=0.12,
):
    bounds, lo, hi = validate_bounds(bounds)
    population_size, generations, elite_fraction, crossover_rate, mutation_scale = (
        validate_ga_parameters(
            population_size, generations, elite_fraction, crossover_rate, mutation_scale
        )
    )
    rng = np.random.default_rng(seed)
    dim = len(bounds)
    pop = rng.uniform(lo, hi, size=(population_size, dim))
    n_elite = max(2, int(round(population_size * elite_fraction)))
    history, evals = [], 0
    best_x, best_f = None, np.inf
    for gen in range(generations):
        f = np.array([objective(ind) for ind in pop], dtype=float)
        evals += population_size
        finite = np.isfinite(f)
        if not np.any(finite):
            continue
        order = np.argsort(np.where(finite, f, np.inf))
        if f[order[0]] < best_f:
            best_f, best_x = float(f[order[0]]), pop[order[0]].copy()
        history.append(best_f)
        elites = pop[order[:n_elite]].copy()
        pool = pop[order[: max(n_elite, population_size // 2)]]
        children = [*elites]
        anneal = max(0.08, 1.0 - gen / max(generations - 1, 1))
        while len(children) < population_size:
            p1, p2 = pool[rng.integers(len(pool), size=2)]
            if rng.random() < crossover_rate:
                alpha = rng.random(dim)
                child = alpha * p1 + (1 - alpha) * p2
            else:
                child = p1.copy()
            sigma = mutation_scale * (hi - lo) * anneal
            child += rng.normal(0.0, sigma, size=dim)
            child = np.clip(child, lo, hi)
            children.append(child)
        pop = np.asarray(children[:population_size])

    f = np.array([objective(ind) for ind in pop], dtype=float)
    evals += population_size
    finite = np.isfinite(f)
    if np.any(finite):
        idx = int(np.argmin(np.where(finite, f, np.inf)))
        if f[idx] < best_f:
            best_f, best_x = float(f[idx]), pop[idx].copy()

    success = bool(best_x is not None and np.isfinite(best_f))
    message = (
        "Completed the configured GA evaluation budget with a finite best objective."
        if success
        else "GA did not produce a finite objective value."
    )
    return OptimizationResult(best_x, best_f, history, evals, success, message)
