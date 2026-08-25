import numpy as np

from lyapunov_stability.optimization import genetic_algorithm, particle_swarm


def sphere(x):
    return float(np.sum(np.asarray(x) ** 2))


def test_ga_reproducible():
    bounds = [(-2, 2)] * 3
    a = genetic_algorithm(sphere, bounds, seed=3, population_size=20, generations=8)
    b = genetic_algorithm(sphere, bounds, seed=3, population_size=20, generations=8)
    assert np.allclose(a.x, b.x)
    assert a.fun == b.fun


def test_pso_reproducible():
    bounds = [(-2, 2)] * 3
    a = particle_swarm(sphere, bounds, seed=4, swarm_size=20, iterations=8)
    b = particle_swarm(sphere, bounds, seed=4, swarm_size=20, iterations=8)
    assert np.allclose(a.x, b.x)
    assert a.fun == b.fun


def test_ga_rejects_invalid_bounds_and_hyperparameters():
    import pytest

    with pytest.raises(ValueError, match="strictly smaller"):
        genetic_algorithm(sphere, [(1.0, 1.0)], population_size=4, generations=2)
    with pytest.raises(ValueError, match="population_size"):
        genetic_algorithm(sphere, [(-1.0, 1.0)], population_size=1, generations=2)
    with pytest.raises(ValueError, match="elite_fraction"):
        genetic_algorithm(sphere, [(-1.0, 1.0)], elite_fraction=0.0)
    with pytest.raises(ValueError, match="crossover_rate"):
        genetic_algorithm(sphere, [(-1.0, 1.0)], crossover_rate=1.1)


def test_pso_rejects_invalid_bounds_and_hyperparameters():
    import pytest

    with pytest.raises(ValueError, match="finite"):
        particle_swarm(sphere, [(0.0, np.inf)], swarm_size=4, iterations=2)
    with pytest.raises(ValueError, match="swarm_size"):
        particle_swarm(sphere, [(-1.0, 1.0)], swarm_size=1, iterations=2)
    with pytest.raises(ValueError, match="inertia"):
        particle_swarm(sphere, [(-1.0, 1.0)], inertia=-0.1)
