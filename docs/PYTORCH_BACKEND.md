# PyTorch backend

The original research used an analytically differentiated one-hidden-layer tanh Lyapunov candidate. The maintained repository independently reimplements that candidate in Python and also exposes it as a PyTorch `nn.Module`.

For `K` hidden neurons,

`V(x) = A tanh(W x + H) + beta`.

The Python parameterization computes `beta = -A tanh(H)` so that `V(0)=0`. It orthogonally projects the raw output weights onto the null space of the equilibrium-gradient constraint, making `grad V(0)=0` up to numerical precision.

`W`, `H`, `A` and `beta` are registered as PyTorch **buffers**, because this module is used for representation/autodiff checks rather than gradient-based parameter training.

## No backpropagation-based training claim

The candidate parameters used in the experiments are selected by derivative-free **GA or PSO**. The repository does not claim that the neural Lyapunov candidate is trained by SGD/backpropagation.

PyTorch is used for:

- an actual `nn.Module` representation of the neural candidate;
- `torch.func.grad` automatic differentiation; and
- `torch.func.hessian` automatic differentiation.

The evolutionary optimization path evaluates thousands of candidates and therefore uses the analytically equivalent vectorized NumPy expressions rather than constructing autograd graphs for every fitness call.

## Cross-checks

The test suite compares, across multiple candidates and points:

- analytical value vs. PyTorch forward value;
- analytical gradient vs. `torch.func.grad`;
- analytical Hessian at the origin vs. `torch.func.hessian`;
- `V(0)` and `grad V(0)` constraints; and
- the continuous local decrease Hessian against `torch.func.hessian` applied directly to `G(x)=grad(V(x))^T f(x)`; and
- the discrete local decrease Hessian against `torch.func.hessian` applied directly to `G(x)=V(f(x))-V(x)`, for multiple deterministic neural candidates.

PyTorch therefore provides a genuine independent derivative implementation without changing the derivative-free optimization methodology.


The simplified local Hessian formulas are used only after checking `f(0)=0` and `grad V(0)=0` within documented numerical tolerances.
