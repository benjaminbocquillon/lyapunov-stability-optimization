# Scientific scope and terminology

## What the repository tests

For an equilibrium at the origin, the maintained implementation searches for a parameterized candidate `V`. Outside the equilibrium, the sampled asymptotic-stability inequalities are

- `V(x) > 0`; and
- `G(x) < 0`, with `G = grad(V)^T f(x)` in continuous time and `G = V(f(x)) - V(x)` in discrete time.

Before any region is reported, the system and selected candidate must pass local numerical checks:

- `||f(0)||_inf <= 1e-12` (explicit origin-equilibrium check);
- the supplied `jacobian_origin` passes at least **two** of the three default central-finite-difference scales (`1e-4`, `1e-5`, `1e-6`) within the documented numerical tolerance; per-scale residuals are recorded;
- `|V(0)| <= 1e-10`;
- `||grad V(0)||_inf <= 1e-10`;
- `lambda_min(H_V(0)) > 1e-9`; and
- `lambda_max(H_G(0)) < -1e-9`.

For continuous time, `H_G(0) = J^T H_V + H_V J`; for discrete time, `H_G(0) = J^T H_V J - H_V`. These closed-form expressions are evaluated only after numerically checking both `f(0)=0` and `grad V(0)=0`; without those assumptions the simplified formulas are not valid.

The optimizer objective discourages locally invalid candidates, and the experiment pipeline performs an explicit final local gate before validation. Optimizer completion is recorded separately from scientific feasibility.

## Method 1 and Method 2

Method 1 uses the sampled point count

`P1 = #{x != 0 : V(x) > eps_V and G(x) < -eps_G}`

and minimizes the Python-normalized objective `Q1 = -P1/N`. It is a discontinuous finite point-count criterion. A posterior level-set construction is therefore required.

Method 2 first estimates a sampled `c*` by lowering the threshold at points where the decrease condition fails, then counts sampled points satisfying `V<c*`, positivity and decrease. It directly targets the level-set region during optimization.

These are maintained Python adaptations of the published formulations, not claims of exact MATLAB implementation identity.

## How the reported region is built

For a fixed threshold `c`, the regular-grid mask is built **only** from the sublevel condition `V(x) < c`. The 4-connected component containing the origin is retained. Only after that construction are positivity and decrease checked independently inside the component.

Therefore the reported diagnostics `bad_v_inside`, `bad_g_inside` and `bad_union_inside` are not tautologically zero by mask construction.

The current regular-grid and connected-component implementation is intentionally specialized to two state dimensions and requires an odd resolution so that the origin is an actual grid node.

## Adaptive refinement and frozen audit

Reference search uses a `21×21` grid. With candidate parameters frozen, the sampled threshold can only decrease through adaptive checks on

`21×21 -> 101×101 -> 201×201`.

For a finite refined threshold, the maintained public protocol then applies a fixed `0.98` multiplicative safety factor (a 2% holdback). This is a **heuristic numerical guard band** and is not a theorem, Lipschitz bound, or certified mesh-error estimate.

The reported threshold is then frozen. The diagnostic figure distinguishes the adaptive thresholds **before** the 2% holdback from the reported frozen threshold **after** the holdback. An independent deterministic audit evaluates 100,000 uniformly sampled points (`seed=20260825`) without changing `c`. Separately, 2,001 samples per box edge are used to test sampled boundary contact.

The regular-grid reported fraction refers to the **4-connected component containing the origin**. The random frozen audit is intentionally more conservative: because connectivity is not inferred from an unstructured random cloud, it tests the **entire sampled sublevel `V<c`**, including any disconnected sampled lobes. Its `sampled_sublevel_fraction` is therefore an audit diagnostic and is not the same geometric metric as the reported-grid connected-component fraction. The boundary test likewise checks the full sampled sublevel; this can conservatively label a run `search_box_limited` if a disconnected low-`V` lobe reaches the box boundary.

The audit reports independent counts for positivity failures, decrease failures and their union.

## Validation statuses

`sampled_enclosed`
: No sampled violation was found by the frozen audit and the sampled sublevel set did not reach the explored box boundary.

`search_box_limited`
: The sampled sublevel set reaches the search-box boundary, or the sampled procedure did not find a finite boundary. The correct interpretation is that the tested part of the sampled box passed the stated inequalities; the true level-set/DoA boundary was not identified.

`audit_failed`
: The frozen audit found at least one sampled point inside the frozen sublevel threshold that violates positivity or decrease. The CLI does not report this as a validated region and exits non-zero.

`no_admissible_region`
: No positive sampled region is available under the current threshold/protocol.

## What “enclosed” means here

`sampled_enclosed` means **enclosed within the sampled search box according to the stated numerical boundary test**. It is deliberately not phrased as a proof that a mathematically exact continuous level set has been completely identified.

## What the results do not mean

A finite grid and a finite random audit do not enumerate the continuum. Consequently:

- a reported region is not a formal continuous-domain certificate;
- a 100% result marked `search_box_limited` is not the exact domain of attraction;
- a point outside a green region is **not** classified as unstable; and
- `outside: no conclusion` is the required interpretation.

The PhD work discusses robustness with respect to mesh discretization. A formal public verifier would require additional certified between-sample bounds (for example interval or proven Lipschitz bounds), which this repository intentionally does not claim to implement.
