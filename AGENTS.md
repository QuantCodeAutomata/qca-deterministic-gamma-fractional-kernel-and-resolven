# Repository Notes

## Project layout
```
src/   – Python modules
tests/ – test suite
data/  – input data
exp/   – experiment scripts
results/ – output artefacts
```

## src/deterministic_kernels.py
Implements deterministic kernel utilities for stochastic Volterra integral equations
with gamma/fractional kernels.  All seven public functions:

| Function | Purpose |
|---|---|
| `kernel_gamma(alpha, rho, t)` | Gamma kernel K_{α,ρ}(t); returns 0 at t=0 |
| `f_gamma_laplace_inversion(alpha, rho, lambda_, t_grid)` | Resolvent density via mpmath Talbot inversion; module-level dict cache keyed by (α,ρ,λ,n,t_min,t_max) |
| `R_from_f(f, t_grid)` | Survival R(t)=1-∫f; uses scipy.integrate.cumulative_trapezoid |
| `convolution_K_f(K, f, t_grid)` | O(n²) trapezoidal convolution; K[0]=0 handles singularity |
| `asymptotic_level(alpha, rho, lambda_)` | Long-time level; 0 when rho=0 |
| `validate_resolvent_identity(K, f, t_grid, lambda_)` | Residual of f+λ(K*f)=λK |
| `monotonicity_violations(R)` | Count R[i+1]>R[i] |

### Key design choices
- `mp.dps = 25` is set/restored around every `mpmath.invertlaplace` call to avoid
  polluting global mpmath state.
- Time string `str(t_grid[i])` is passed to `mpmath.mpf()` to avoid float→mpf
  precision loss on the time argument.
- `__main__` guard runs a self-test: alpha=0.9, rho=0, lambda_=0.2, T=10, n=2000
  (~13 s for the Laplace inversion loop; convolution in ~0.02 s).
- Resolvent residual max|residual| ≈ 6e-4 at these parameters (trapezoidal error).

### Dependencies
`numpy`, `scipy.special`, `scipy.integrate`, `mpmath` – no others.

## src/gaussian_convolution.py
Analytical Gaussian covariance construction for the semi-integrated Euler scheme
(Appendix A of the SVIE paper).

| Function | Purpose |
|---|---|
| `compute_interval_covariance(f, t_grid, l, dt)` | 2×2 covariance of [ΔW_l, I_l] via Itô isometry + 64-point trapezoidal subgrid |
| `sample_gaussian_increment(cov_matrix, M, rng)` | Sample M realisations of [ΔW_l, I_l] via lower Cholesky + standard normals; returns (M, 2) |
| `compute_future_covariance(f, t_grid, l, k, dt)` | Cross-covariance Cov(I_l, ∫f(t_k−s)dW_s) for k>l via 64-point trapezoid |

### Key design choices
- `_N_SUB = 64` interior sub-grid points balance accuracy vs. cost for all three functions.
- `np.interp` on `(tau, t_grid, f)` handles arbitrary argument positions within [0,T].
- The 2×2 matrix is guaranteed PSD by Cauchy–Schwarz; Cholesky works without regularisation.
- `f_lambda[k:0:-1]` gives [f[k], f[k-1], …, f[1]] efficiently for the convolution index.

### Accuracy (exponential kernel λ=2, n=50 steps)
- Cov(ΔW, I): computed vs analytic error < 6e-5
- Cov(I, I): computed vs analytic error < 3e-4
- Cross-cov (l=0, k=5): computed vs analytic relative error < 3e-4

## src/simulate_svie.py
Monte Carlo SVIE path simulator using the semi-integrated Euler (diagonal) scheme.
Imports from `gaussian_convolution`.

| Function | Purpose |
|---|---|
| `simulate_paths_transformed(...)` | Full path simulation for stabilized/intrinsic mechanisms, batch-processed |
| `simulate_coupled_paths(...)` | Coupled paths (shared DW) across multiple initial conditions |

### Euler approximation used
`G_l(t_k) ≈ f_lambda[k−l] * DW_l`  where `DW_l ~ N(0, dt)`.

This gives: `X_{t_k} = det_k + (1/λ) * Σ_{l<k} varsigma[l]*sigma(X[l])*f[k−l]*DW[l]`

### Key design choices
- The discrete convolution `Σ a[l]*f[k−l]` is computed as `a[:k].T @ f_lambda[k:0:-1]`
  (BLAS matrix-vector multiply, O(k·M) per step, O(n²·M) total per batch).
- `a[l] = varsigma[l]*sigma(X[l])*DW[l]` is computed sequentially before it's needed.
- Batching over M_total paths controls peak memory to O(n·batch_size).
- `simulate_coupled_paths` generates DW once before the loop over X0_values so all
  initial conditions share exactly the same Brownian noise.
- mu_func is integrated by left-rectangle rule: `mu_cumsum[k] = dt*sum_{j<k} mu[j]`.

### Mechanisms
- **stabilized**: `det_k = m0 + (X0−m0)*R_lambda[k]` (per-path, depends on X0)
- **intrinsic**: `det_k = phi_func[k]` (broadcast scalar, same for all paths)

### Dependencies
`numpy`, `scipy.linalg`, `gaussian_convolution` (local).

## src/stabilizer_solver.py
Stabilized fake-stationarity mechanism (Experiment 3). Solves the stabilizer
Volterra equation c·λ²·(1−R²(t)) = (f²⋆σ²)(t) for varsigma² using a
lower-triangular piecewise-linear discretization.

| Function | Purpose |
|---|---|
| `solve_stabilizer_gamma(alpha, rho, lambda_, c, t_grid, f, R)` | Lower-triangular recursive solve; n_sub=4 Gauss–trapezoid subpoints per interval; clips negatives to 0, logs those with magnitude > 1e-8 |
| `compute_varsigma(varsigma2)` | sqrt(max(varsigma2, 0)) element-wise |
| `validate_stabilizer(varsigma2, f, t_grid, lambda_, c, R)` | Returns dict with max_residual, min_varsigma2, is_nondecreasing, is_concave; uses trapezoidal convolution |
| `asymptotic_varsigma(c, lambda_, f, dt)` | Theoretical varsigma_∞ = sqrt(c·λ²/‖f‖₂²) assuming ell_infty=0 (rho=0 case) |

### Key design choices
- `A_{k,j,0}` and `A_{k,j,1}` are computed by changing variables to xi ∈ [0,1] on each sub-interval; `tau[j,i] = (k-j-xi[i])*dt`, then `np.trapz` over the xi axis (vectorized over j).
- `known_sum = dot(varsigma2[0:k], A0) + dot(varsigma2[1:k], A1[0:k-1])` with `lhs_coeff = A1[k-1]`.
- Residual stored as `RHS_k − (known_sum + lhs_coeff * clipped_varsigma2[k])`; zero if no clipping.
- `validate_stabilizer` uses simple O(n²) trapezoidal convolution (f²_reversed ⋆ varsigma2) independently of the solver.

### Dependencies
`numpy`, `scipy.special`, `scipy.integrate`, `logging`.

## src/deterministic_intrinsic.py
Intrinsic fake-stationarity mechanism (Experiment 2). Builds the deterministic
building blocks for the intrinsic SVIE: h_{λ,c}, g, mu, phi, g0.

| Function | Purpose |
|---|---|
| `compute_h_lambda_c(f_lambda, t_grid, lambda_, c)` | h(t) = sqrt(1 − (c·λ²)⁻¹·∫₀ᵗ f²) via cumulative_trapezoid; clips tiny negatives < 1e-10 |
| `compute_g_intrinsic(h, m0, lambda_)` | g(t) = λ·m0·(1−h(t)) |
| `compute_mu_intrinsic(g, f_lambda, t_grid, lambda_, m0, alpha)` | mu = g + (1/λ)·D^α g; Caputo via Grunwald-Letnikov with recurrence w_j = w_{j-1}·(j-1-α)/j |
| `compute_phi_intrinsic(mu, K, t_grid, lambda_, m0)` | phi(t) = 1 − λ·∫₀ᵗ K(t−s)·(mu(s)/(λ·m0)−1)ds; O(n²) trapezoid |
| `compute_g0_transformed(mu, R, t_grid, lambda_, m0)` | g0(t) = ∫₀ᵗ R(t−s)·mu(s)ds; O(n²) trapezoid |

### Key design choices
- GL weights: `weights[0]=1`, `weights[j] = weights[j-1]*(j-1-alpha)/j`; these equal `(-1)^j * C(alpha,j) = Gamma(j-alpha)/(Gamma(-alpha)*Gamma(j+1))`.
- For `k=0`: `D_alpha_g[0] = weights[0]*g[0]/dt^alpha = 0` since `g[0]=0`; `mu[0]=g[0]` is set explicitly for clarity.
- `K[0]=0` by `kernel_gamma` convention so the singular endpoint is handled automatically in the trapezoid sums.

### Dependencies
`numpy`, `scipy.special`, `scipy.integrate`.

## src/covariance_limit.py
Theoretical limiting covariance for Experiment 6. Computes the asymptotic
covariance C_{f_λ}(t1,t2) and assembles empirical/theoretical comparison tables.

| Function | Purpose |
|---|---|
| `compute_limiting_covariance(t1, t2, f_lambda, t_grid, varsigma_infty, lambda_, v0, c, ell_infty)` | Trapezoid integral of f(lag+u)·f(u) over [0, U], U=10·max(lag,1); warns if tail > 1% of total |
| `compute_empirical_covariance(X_shifted, t1_idx, t2_idx)` | Cov(X_shifted[t1_idx], X_shifted[t2_idx]) via np.cov |
| `covariance_convergence_table(X_paths, t_grid, shift_origins_idx, lag_pairs_idx, ...)` | Returns (empirical (n_origins×n_lags), theoretical (n_lags,)) arrays |

### Key design choices
- `_N_INTEGRAL = 2000` trapezoid points for the improper-integral approximation.
- `f` evaluated outside `[0, T_max]` is set to 0 via `np.where` + `np.interp`.
- `covariance_convergence_table` slices `X_shifted = X_paths[u_j:, :]` for each origin and delegates to `compute_empirical_covariance`.
- Theoretical targets are computed once per lag pair (not per origin) since they are shift-invariant.
- Return type is `Tuple[np.ndarray, np.ndarray]` (empirical table + theoretical vector).

### Dependencies
`numpy`, `scipy.integrate`, `logging`.
