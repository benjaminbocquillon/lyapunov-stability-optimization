from lyapunov_stability.experiments import continuous_neural

result, _, _ = continuous_neural(seed=0, budget="full")
print(result.to_dict())
