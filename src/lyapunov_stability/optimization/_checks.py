from __future__ import annotations

import numpy as np

from .._checks import nonnegative_finite, positive_int, probability


def validate_bounds(bounds) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bounds = np.asarray(bounds, dtype=float)
    if bounds.ndim != 2 or bounds.shape[1] != 2 or bounds.shape[0] < 1:
        raise ValueError("bounds must have shape (n_parameters, 2) with n_parameters >= 1.")
    if not np.all(np.isfinite(bounds)):
        raise ValueError("bounds must contain only finite values.")
    lo, hi = bounds[:, 0], bounds[:, 1]
    if np.any(lo >= hi):
        raise ValueError("Every lower bound must be strictly smaller than its upper bound.")
    return bounds, lo, hi


def validate_ga_parameters(
    population_size,
    generations,
    elite_fraction,
    crossover_rate,
    mutation_scale,
):
    return (
        positive_int(population_size, "population_size", minimum=2),
        positive_int(generations, "generations"),
        probability(elite_fraction, "elite_fraction", allow_zero=False),
        probability(crossover_rate, "crossover_rate"),
        nonnegative_finite(mutation_scale, "mutation_scale"),
    )


def validate_pso_parameters(swarm_size, iterations, inertia, cognitive, social):
    return (
        positive_int(swarm_size, "swarm_size", minimum=2),
        positive_int(iterations, "iterations"),
        nonnegative_finite(inertia, "inertia"),
        nonnegative_finite(cognitive, "cognitive"),
        nonnegative_finite(social, "social"),
    )
