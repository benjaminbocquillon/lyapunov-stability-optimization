from lyapunov_stability.experiments import discrete_neural

result, _, _ = discrete_neural(seed=0, budget="full")
print(result.to_dict())
