# Lyapunov Stability Optimization

**Automatic search for Lyapunov functions and numerically sampled Lyapunov sublevel-set regions for nonlinear dynamical systems.**

This repository is a modern **Python/PyTorch reimplementation** of methods developed during PhD research whose original implementation was written in **MATLAB**. The original doctoral/industrial research code is **not distributed** here.

The research question is practical: given a nonlinear dynamical system, can derivative-free global optimization construct a Lyapunov candidate and enlarge a region around an equilibrium in which the Lyapunov inequalities are numerically satisfied?

The repository focuses on that methodology—not on controller synthesis—and contains only public academic or synthetic benchmark systems. It was independently rewritten from the publicly described equations, pseudo-code and benchmarks; no proprietary industrial model, dataset, Simulink asset, or original employer/research code is included.

> **Original research implementation:** MATLAB (not distributed here)  
> **Public maintained implementation:** independently rewritten Python + PyTorch  
> **Optimization:** Genetic Algorithm (GA) and Particle Swarm Optimization (PSO)  
> **Systems:** continuous- and discrete-time nonlinear dynamics  
> **Candidates:** 2-D quadratic and one-hidden-layer tanh neural Lyapunov functions

---

## What this repository demonstrates

- translating published nonlinear-systems research into a tested Python/PyTorch package;
- combining Lyapunov theory with derivative-free global optimization (GA/PSO);
- using PyTorch autodiff as an independent derivative/Hessian check rather than as a marketing-only dependency;
- designing reproducible numerical validation with explicit failure modes, held-out audit sampling and provenance hashes;
- separating historical MATLAB research results from new, independently rerun Python experiments.

The repository is intentionally narrow: it is a research-to-software demonstration around automatic Lyapunov-function search, not a general control or deep-learning framework.

---

## Method 1 vs. Method 2

For sampled non-equilibrium points \(x_i\), define

\[
G(x)=\begin{cases}
\nabla V(x)^\top f(x), & \dot x=f(x),\\
V(f(x))-V(x), & x_{k+1}=f(x_k).
\end{cases}
\]

After the local Lyapunov conditions at the equilibrium have passed, the maintained implementation compares two **discrete point-count objectives**:

**Method 1 — pointwise objective**

\[
P_1=\#\{x_i\neq0:V(x_i)>\varepsilon_V\;\land\;G(x_i)<-\varepsilon_G\},
\qquad Q_1=-\frac{P_1}{N}.
\]

It directly rewards points satisfying both inequalities. A level-set construction is therefore performed after the search.

**Method 2 — direct level-set objective**

First, the sampled threshold \(c^*\) is reduced at points where the decrease condition fails. The objective then rewards points lying inside the corresponding sampled sublevel set and satisfying the Lyapunov signs:

\[
P_2=\#\{x_i\neq0:V(x_i)<c^*,\;V(x_i)>\varepsilon_V,\;G(x_i)<-\varepsilon_G\},
\qquad Q_2=-\frac{P_2}{N}.
\]

This is the maintained Python adaptation of the historical Method 2; it is not presented as a byte-for-byte reproduction of the MATLAB implementation.

Both methods are compared below on the same difficult nonlinear benchmark, with the same 2-D quadratic candidate family, custom GA, search budget, seeds, search box and validation protocol.

![Method 1 versus Method 2](results/figures/method1_vs_method2.png)

*Representative audited run, seed 0. The table below reports all ten seeds.*

Across **10 independent seeds (0–9)**, the final `201×201` reported-grid fractions are:

| Python/PyTorch experiment | Method 1 | Method 2 |
|---|---:|---:|
| Mean reported-grid fraction | **24.73%** | **47.19%** |
| Population standard deviation (`ddof=0`) | 0.36 pp | 0.74 pp |
| Min–max | 24.05–25.09% | 45.19–47.79% |
| Frozen-audit passes | 10/10 | 10/10 |
| Enclosed within the sampled search box | 10/10 | 10/10 |

For **this benchmark and protocol only**, Method 2 retains about **1.91×** the reported-grid fraction of Method 1 on average.

The green area is a numerically sampled sublevel-set region. Outside it, **no stability conclusion is made**; the complement is never labeled “unstable.”

---

## Validation protocol

The search itself uses a deliberately small `21×21` grid. Candidate parameters are then frozen while the sampled threshold is adaptively refined on

`21×21 → 101×101 → 201×201`.

At each level, the region is constructed from the sublevel condition `V(x) < c` first. Only afterwards are `V(x) > 0` and the decrease inequality checked inside that region. This avoids validating a mask that was already prefiltered by the same inequalities.

For finite thresholds, the public protocol applies a fixed **98% safety factor (2% holdback)** to the refined sampled `c`. This is a transparent numerical guard band, **not** a formal discretization-error bound. The resulting threshold is then frozen and audited using:

- **100,000 deterministic uniform-random points** (`seed=20260825`), which never modify `c`; and
- **2,001 samples per search-box edge** to detect sampled boundary contact.

The `201×201` reported-grid fraction uses the **4-connected component containing the origin**. The unstructured random audit does not infer connectivity: it deliberately checks the **entire sampled sublevel `V<c`**, including any disconnected sampled lobes. Its `sampled_sublevel_fraction` is therefore a conservative audit diagnostic, not the same geometric metric as the reported-grid fraction. The boundary audit follows the same full-sublevel convention.

A run is labeled:

- `sampled_enclosed` when the frozen audit finds no sampled violation and the sampled sublevel set does not reach the search-box boundary;
- `search_box_limited` when the sampled region reaches the box boundary or no finite boundary is detected;
- `audit_failed` when the independent frozen audit finds a sampled Lyapunov violation.

This remains **numerical validation by finite sampling**, not a formal certificate over a continuum.

![Coarse-to-fine validation](results/figures/coarse_to_fine.png)

The illustrated quick-search candidate intentionally exposes a resolution effect. The first three panels show the **adaptive thresholds before the 2% holdback**; the final panel shows the **reported frozen threshold after the holdback**, which is the threshold used by the independent audit. Its boundary still reaches the chosen box, so the example is explicitly marked `search_box_limited`.

See [Scientific scope](docs/SCIENTIFIC_SCOPE.md) and [Reproducibility](docs/REPRODUCIBILITY.md).

---

## Continuous and discrete time

For a continuous-time system

\[
\dot x=f(x),
\]

the decrease quantity is

\[
G(x)=\dot V(x)=\nabla V(x)^\top f(x).
\]

For a discrete-time system

\[
x_{k+1}=f(x_k),
\]

the same framework uses

\[
G(x)=\Delta V(x)=V(f(x))-V(x).
\]

The public NCTA discrete benchmark uses a 12-neuron tanh candidate and PSO. Across 10 seeds, the full sampled `[-1,1]^2` box passes both the `201×201` reported grid and the frozen 100,000-point audit. Every run is therefore marked **search-box limited**: the experiment did not identify the true boundary, and there is **no conclusion outside the sampled box**.

![Discrete sampled region](results/figures/discrete_region.png)

---

## PyTorch: representation and autodiff, not backprop training

The neural candidate is exposed as a PyTorch `nn.Module`. `V(0)=0` is imposed algebraically and the output weights are projected so that `∇V(0)=0` up to numerical precision. Fixed tensors are registered as PyTorch buffers.

PyTorch automatic differentiation independently checks analytical values, gradients and Hessians. Candidate parameters themselves are selected by **GA/PSO**, not by gradient descent or backpropagation. The evolutionary search uses the analytically equivalent vectorized NumPy path to avoid rebuilding autograd graphs for every population evaluation.

The tests compare analytical expressions and PyTorch autodiff for multiple candidates and points.

See [PyTorch backend](docs/PYTORCH_BACKEND.md).

---

## Quick start

For a CPU-only environment (recommended for this repository), create the virtual environment first:

```bash
python -m venv .venv
```

Activate it with the command for your shell:

```bash
# Linux/macOS (bash/zsh)
source .venv/bin/activate

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Windows Command Prompt (cmd.exe)
.venv\Scripts\activate.bat
```

Then install CPU-only PyTorch and the development dependencies:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python -m pip install -e ".[dev]"
pytest
```

On macOS, the standard PyTorch wheel does not bundle CUDA; see [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for the platform-specific installation and the pinned reference environment.

Run a fast smoke reproduction:

```bash
lyapunov-reproduce all --quick --seed 0
```

Run full reference experiments:

```bash
lyapunov-reproduce discrete --seed 0
lyapunov-reproduce method2 --seed 0
```

Regenerate the 10-seed result files and final figures:

```bash
python scripts/run_final_benchmarks.py
python scripts/generate_final_figures.py
```

---

## Repository structure

```text
src/lyapunov_stability/
├── candidates/        # quadratic + neural/PyTorch Lyapunov candidates
├── systems/           # public continuous/discrete benchmark dynamics
├── stability/         # G(x), local conditions, Method 1 / Method 2 objectives
├── optimization/      # seeded custom GA and PSO
├── validation/        # 2-D grids, sublevel sets, refinement + frozen audit
├── experiments.py     # reference experiment definitions
├── plotting.py
└── cli.py

tests/                 # mathematical, autodiff, negative-path and reproducibility tests
results/               # versioned JSON results + generated figures
docs/                  # scientific scope, provenance and reproduction notes
scripts/               # benchmark and figure regeneration
```

### Dimensional scope

The bundled benchmark systems, quadratic candidate, regular-grid validation, connected-component logic and plotting utilities are currently **2-D**. `NeuralLyapunov` can be parameterized with another state dimension, but the surrounding validation/benchmark pipeline intentionally rejects non-2-D use until that tooling is generalized.

---

## Historical MATLAB research vs. Python reproduction

The original research and published experiments were developed in MATLAB. **The original MATLAB research code is intentionally not distributed here.** This repository does not retroactively present the Python code as the software used for the publications.

The maintained implementation was independently rewritten in Python/PyTorch from the methodology and academic benchmarks described in the public thesis and publications. The historical and current protocols differ in candidate parameterization, optimizer implementation, domains and validation details, so current numbers are **new Python experiments**, not strict numerical reproductions of every historical table.

- [Historical results and protocol comparison](docs/HISTORICAL_RESULTS.md)
- [Current Python/PyTorch results](docs/PYTHON_RESULTS.md)
- [Provenance and disclosure scope](docs/PROVENANCE.md)

---

## Scientific scope

Before a region can be reported, the system must first pass an explicit equilibrium check `||f(0)||_inf <= 1e-12`. The supplied analytical Jacobian at the origin is also checked against deterministic central finite differences at three default step sizes; at least two scales must pass and all per-scale residuals are recorded. This is a numerical consistency sanity check, not a formal derivative proof. The final candidate must then pass `V(0)=0`, `∇V(0)=0`, a positive-definite local Hessian of `V`, and a negative-definite local Hessian of `G`, within stated numerical tolerances. The local formulas `H_G = J.T @ H_V + H_V @ J` (continuous time) and `H_G = J.T @ H_V @ J - H_V` (discrete time) are used only under the checked assumptions `f(0)=0` and `∇V(0)=0`. The CLI returns a non-zero status if local validity or the frozen audit fails.

A reported region means only that the implemented conditions passed the stated finite-sampling protocol. It does **not** turn a finite grid or random audit into a formal continuous-domain certificate, and it does **not** imply instability outside the region.

See [SCIENTIFIC_SCOPE.md](docs/SCIENTIFIC_SCOPE.md).

---

## Publications behind the repository

- B. Bocquillon, P. Feyel, G. Sandou, P. Rodriguez-Ayerbe, **“Efficient Construction of Neural Networks Lyapunov Functions with Domain of Attraction Maximization,”** ICINCO, 2020. DOI: `10.5220/0009883401740180`.
- B. Bocquillon, P. Feyel, G. Sandou, P. Rodriguez-Ayerbe, **“Computation of Neural Networks Lyapunov Functions for Discrete and Continuous Time Systems with Domain Of Attraction Maximization,”** NCTA / IJCCI, 2020. DOI: `10.5220/0010176504710478`.
- B. Bocquillon, P. Feyel, G. Sandou, P. Rodriguez-Ayerbe, **“A Comprehensive Framework to Determine Lyapunov Functions for a Set of Continuous Time Stability Problems,”** IECON, 2022. DOI: `10.1109/IECON49645.2022.9969016`.
- B. Bocquillon, **“Méthodes d'entraînement pour l'analyse de la stabilité d'un système complexe,”** PhD thesis, Université Paris-Saclay / CentraleSupélec, 2024.
- E. Najafi, R. Babuška, G.A.D. Lopes, **“A fast sampling method for estimating the domain of attraction,”** *Nonlinear Dynamics* 86(2), 823–834, 2016. DOI: `10.1007/s11071-016-2926-7`.

BibTeX entries are available in [`references.bib`](references.bib).

---

## Reproducibility

All maintained numerical values shown above are generated by this Python/PyTorch repository and stored under `results/data/`. Seeds, optimizer budgets, tolerances, equilibrium diagnostics, Jacobian-consistency diagnostics, environment versions and audit settings are recorded in the JSON files. Reported standard deviations use the **population convention (`ddof=0`)**. Runtime and machine/environment metadata are recorded for provenance but are not treated as deterministic scientific outputs. Final figures are regenerated from the versioned candidate parameters in those JSON files rather than by rerunning GA/PSO; `results/data/figure_manifest.json` records the source JSON, seed, budget, system, method, validation status, SHA-256 hashes of the figure/data files and a content hash of the maintained source tree for each generated figure set.

See [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Copyright and reuse

No open-source license is granted by this repository. The source is published for inspection, research discussion, reproducibility review and professional evaluation. Reuse, redistribution, or incorporation into another project requires prior permission from the copyright holder, except where otherwise permitted by applicable law or platform terms. See [`NOTICE.md`](NOTICE.md).
