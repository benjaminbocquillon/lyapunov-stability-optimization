from lyapunov_stability.experiments import difficult_quadratic

for method in (1, 2):
    result, _, validation = difficult_quadratic(method=method, seed=0, budget="full")
    print(method, result.objective, validation.validation_status)
