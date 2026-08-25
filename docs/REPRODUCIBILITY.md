# Reproducibility

## Installation

Python 3.10+ is targeted. Core dependencies are NumPy, Matplotlib and PyTorch; tests use pytest. SciPy is not required by the maintained implementation.

### Development installation

If a compatible PyTorch is already installed, create the environment with `python -m venv .venv`, then activate it using the command for your shell:

```bash
# Linux/macOS (bash/zsh)
source .venv/bin/activate

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Windows Command Prompt (cmd.exe)
.venv\Scripts\activate.bat
```

Then install the editable development package:

```bash
python -m pip install -e ".[dev]"
pytest
```

Depending on platform and package-index defaults, installing `torch` from the standard index can select a build with large CUDA runtime dependencies even though these experiments do not require a GPU.

### CPU-only PyTorch installation

For a CPU-only environment, install the CPU PyTorch wheel first from the official PyTorch CPU index, then install this project:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python -m pip install numpy matplotlib pytest ruff
python -m pip install -e . --no-deps
python -m pip check
pytest
```

A GPU build is optional. If GPU support is desired, follow the PyTorch installation selector for the appropriate CUDA/accelerator build, then install this repository normally. The maintained optimization and reference results do **not** depend on GPU execution.

### Reference CPU environment (direct versions)

To match the direct scientific package versions recorded in `requirements-repro.txt` while avoiding CUDA downloads:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
python -m pip install numpy==2.3.5 matplotlib==3.10.8 pytest==9.0.2
python -m pip install -e . --no-deps
```

Install `ruff` separately when reproducing the development/CI checks. These commands pin the direct packages used for the committed scientific outputs; they are still **not** a full transitive lock.

## Reference environment vs. dependency lock

`requirements-repro.txt` pins the **direct package versions** used for the committed reference outputs. It is a compact reference-environment record, not a fully hermetic transitive lock file. The per-run JSON also records the runtime Python implementation/version, OS, architecture/machine, NumPy, PyTorch and Matplotlib versions, plus compact NumPy BLAS/LAPACK backend metadata. PyTorch may include a local build suffix such as `+cpu`.

The committed reference outputs were generated with Python 3.13.5. CI covers Python 3.10, 3.11, 3.12 and 3.13.

## Determinism

The custom GA and PSO use NumPy `Generator` instances with explicit integer seeds. Tests verify reproducibility for fixed seeds.

The reference benchmark uses optimization seeds `0..9`. The frozen audit uses its own fixed seed `20260825` and never modifies the reported threshold.

Wall-clock runtime is machine-dependent and therefore intentionally treated as **non-deterministic metadata**. Candidate parameters, objective values and sampled scientific diagnostics are the deterministic outputs expected to reproduce for the same software stack and seeds.

## Numerical protocol

The analysis is centered at the origin. `DynamicalSystem` checks `||f(0)||_inf <= 1e-12` by default. The supplied analytical `jacobian_origin` is sanity-checked against central finite differences at step sizes `1e-4`, `1e-5` and `1e-6`, with default comparison tolerances `atol=1e-7` and `rtol=1e-5`. By default at least **two of the three scales must pass**; the residual/tolerance/pass flag for every scale is recorded in the result JSON. This detects gross model/Jacobian inconsistencies but is not a formal proof of derivative correctness. The simplified local decrease-Hessian formulas additionally require `grad V(0)=0`.

Reference optimization evaluates candidates on `21×21` regular grids. Candidate parameters are then fixed while `c` is adaptively refined on `21×21`, `101×101` and `201×201`. The adaptive `c` is non-increasing.

For finite `c`, the public protocol reports `0.98 * c_refined`. The 2% holdback is a fixed heuristic numerical margin; it must not be interpreted as a certified discretization bound. In the coarse-to-fine figure, adaptive panels are explicitly labeled **before holdback**, and the final panel uses the exact **reported frozen threshold after holdback**.

A **frozen audit** then evaluates 100,000 deterministic uniformly sampled points with seed `20260825`. It records positivity, decrease and union violations inside the **full sampled frozen sublevel** and does not adjust `c`. This is intentionally more conservative than the regular-grid reported metric, which keeps only the 4-connected component containing the origin; connectivity is not inferred from the unstructured random cloud. Consequently `sampled_sublevel_fraction` is an audit diagnostic, not a second estimate of the reported connected-component area. A dense sampled box-boundary check likewise tests the full sublevel using 2,001 samples per edge.

## Regenerating committed outputs

```bash
python scripts/run_final_benchmarks.py
python scripts/generate_final_figures.py

# Full deterministic scientific regression without rewriting JSON:
python scripts/run_final_benchmarks.py --verify
```

By default, `scripts/run_final_benchmarks.py` uses up to four worker processes to run independent seeds in parallel. Set `LYAPUNOV_BENCHMARK_WORKERS=1` for serial execution; this changes scheduling/runtime only, not the seeded scientific outputs.

The benchmark script runs the optimization experiments and writes:

- `results/data/continuous_neural_10seeds.json`
- `results/data/discrete_neural_10seeds.json`
- `results/data/method1_quadratic_10seeds.json`
- `results/data/method2_quadratic_10seeds.json`
- `results/data/final_summary.json`
- `results/data/figure_continuous_neural_seed71_quick.json`

The final item stores the exact quick-search candidate used for the coarse-to-fine diagnostic figure.

The **figure script does not rerun GA/PSO**. It loads versioned candidate parameters from the JSON files, reconstructs the candidates, reruns only deterministic validation/plotting, and writes `results/data/figure_manifest.json`. The manifest links each figure to its source JSON, seed, budget, system, method and validation status.

Each per-seed JSON entry records the seed, system, budget, search box, parameter bounds, optimizer evaluation count, local-condition margins and tolerances, explicit equilibrium residual/tolerance/validity, Jacobian finite-difference consistency diagnostics, validation/audit protocol, selected parameters and environment versions, OS/architecture and compact NumPy BLAS/LAPACK metadata.

## Historical MATLAB implementation

The original MATLAB research code is not included and is not required to execute this repository. Historical MATLAB numbers are citations to the public thesis/publications and are kept separate from current Python results.


## Source / artifact traceability

`results/data/figure_manifest.json` records SHA-256 hashes for every committed figure and its versioned data source, plus a deterministic content hash over the maintained `src/` and `scripts/` Python files and the reproduction metadata files. This content hash is available before a Git repository exists; once published, the Git commit SHA should be treated as the primary release identifier. `requirements-repro.txt` pins direct packages used for the reference run but is intentionally **not** described as a fully hermetic transitive lock.
