# Historical MATLAB results and protocol differences

This page keeps historical published context separate from the maintained Python/PyTorch experiments. **No original MATLAB source is distributed.** The Python results should not be described as strict numerical reproductions when the protocol differs.

## Historical NCTA / IJCCI 2020 neural experiments

The published neural-Lyapunov experiments used a one-hidden-layer network with `K=12`, a `21×21` grid (441 samples), 49 searched variables in `[-4,4]`, and MATLAB Global Optimization Toolbox algorithms/default settings. Source: Bocquillon et al., NCTA/IJCCI 2020, Section 5 (setup on proceedings p. 476; performance Section 5.4 and Table 1 on p. 477).

Across 10 runs per example, the publication reports:

| Example | Qmin | Qmean | Qstd | Mean time / run (min) |
|---|---:|---:|---:|---:|
| Continuous example 1 | -1 | -0.95 | 0.16 | 68.3 |
| Discrete example 2 | -1 | -0.85 | 0.23 | 154.4 |
| Discrete example 3 | -1 | -0.82 | 0.32 | 149.7 |

A candidate was found in 26 of the 30 runs across those three examples (NCTA/IJCCI 2020, Section 5.4, proceedings p. 477, immediately below Table 1).

## Historical thesis: quadratic vs. neural candidate

The thesis reports 20-run statistics in **Table 4.1, thesis p. 147** (Section 4.3.1.3):

| Candidate | Qmin | Qmean | Qstd | Time / 20 runs (min) |
|---|---:|---:|---:|---:|
| Quadratic | -0.92 | -0.71 | 0.28 | 18.76 |
| Neural network | -1 | -0.86 | 0.19 | 52.9 |

## Historical thesis: optimization / level-set comparison

On three theoretical nonlinear systems defined as equations **(4.1)–(4.3)**, the thesis reports the following largest level-set values in **Table 4.2, thesis p. 148** (Section 4.3.2):

| Method | System 1 | System 2 | System 3 |
|---|---:|---:|---:|
| GA with external constraints | 3.42 | 0.90 | 0.64 |
| GA without external constraint | 3.47 | 0.87 | 0.60 |
| PSO | 3.37 | 0.92 | 0.57 |
| Najafi et al. sampling approach | 2.318 | 0.708 | 0.278 |

## Why the current Python numbers are separate

The headline Method-1/Method-2 Python comparison is intentionally a **new controlled experiment**, not a claim to regenerate the historical MATLAB table.

| Aspect | Historical research examples | Maintained Python comparison |
|---|---|---|
| Implementation | MATLAB | independently rewritten Python/PyTorch |
| Difficult-benchmark state box | `[-1,1]^2` in the thesis discussion | `[-1.5,1.5]^2` stress box |
| Quadratic parameterization | historical 4-variable formulation | 3 raw variables with `P=L L^T` |
| Optimizer | MATLAB GA/default-related settings | custom seeded GA |
| Optimization grid | `21×21` | `21×21` |
| Post-search validation | historical a-posteriori procedures | adaptive `21/101/201`, fixed 2% holdback, frozen 100k-point audit + boundary sampling |
| Statistics | historical tables as published | 10 seeds `0..9`, population std (`ddof=0`) |

For neural experiments, the maintained candidate uses 48 raw search parameters at `K=12`, because `V(0)=0` and the equilibrium-gradient condition are imposed algebraically/projection-wise rather than searching the historical 49-variable form.

These differences are why the repository uses terms such as **reimplementation** and **new Python results** rather than “exact MATLAB reproduction.”

## Public benchmark/source map

- `tangent_continuous`: NCTA/IJCCI 2020, Section 5.2, proceedings p. 476 (Example 1).
- `ncta_discrete_example2`: NCTA/IJCCI 2020, Section 5.3, proceedings p. 476 (Example 2).
- `ncta_discrete_example3`: NCTA/IJCCI 2020, Section 5.3, proceedings p. 477 (Example 3).
- `damped_pendulum`: PhD thesis, Section 4.2.1.1, p. 132.
- `difficult_nonlinear`: PhD thesis, Section 4.3.1.2, p. 146; attributed there to Najafi et al. (2016). The maintained Python comparison deliberately expands the thesis discussion box from `[-1,1]^2` to `[-1.5,1.5]^2`.

## Sampling reference used by the level-set construction

E. Najafi, R. Babuška, G.A.D. Lopes, “A fast sampling method for estimating the domain of attraction,” *Nonlinear Dynamics* 86(2), 823–834 (2016). DOI: `10.1007/s11071-016-2926-7`.
