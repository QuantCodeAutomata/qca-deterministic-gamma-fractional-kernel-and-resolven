# Deterministic Gamma/Fractional Kernel and Resolvent Diagnostics

Numerical experiments on one-dimensional affine **stochastic Volterra integral equations (SVIEs)**
with gamma/fractional kernels, reproducing deterministic and Monte Carlo results for
*fake stationarity* constructions (intrinsic and stabilized mechanisms).

## Experiments

| ID | Title |
|----|-------|
| **Exp 1** | Deterministic gamma/fractional kernel and resolvent diagnostics |
| **Exp 2** | Intrinsic fake stationarity with autonomous quadratic diffusion |
| **Exp 3** | Stabilized fake stationarity with gamma kernel and quadratic diffusion |
| **Exp 4** | Gaussian Type-II fake stationarity and marginal invariance |
| **Exp 5** | Long-run confluence under same-noise coupling in the fractional case |
| **Exp 6** | Long-run shifted covariance and weak L²-stationary limit diagnostics |

## Repository Layout

```
src/      Core modules (kernels, resolvent, stabilizer, simulation)
exp/      Experiment driver scripts (run_exp1.py … run_exp6.py)
tests/    pytest test suite for all src modules
data/     Reserved for any synthetic checkpoints
results/  Saved figures (.png) and RESULTS.md summary
```

## Installation

```bash
pip install numpy scipy matplotlib mpmath
```

All packages are pre-installed in the provided container.

## Running Experiments

```bash
# All experiments (sequentially)
python exp/run_exp1.py
python exp/run_exp2.py
python exp/run_exp3.py
python exp/run_exp4.py
python exp/run_exp5.py
python exp/run_exp6.py
```

Results (figures + RESULTS.md) are written to `results/`.

## Running Tests

```bash
pytest tests/ -v
```

## Key Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| λ | 0.2 | Volterra equation scaling |
| ρ | 0, 0.4, 1.2 | Exponential damping of kernel |
| α | 0.6, 0.7, 0.9 | Fractional exponent (H = α − 1/2) |
| m₀ | 10 | Target mean |
| v₀ | 0.09 | Target variance |
| T | 1–50 | Time horizon |

## Core Modules

- **`deterministic_kernels.py`** — `kernel_gamma`, `f_gamma_laplace_inversion`, `R_from_f`, `asymptotic_level`, `validate_resolvent_identity`, `monotonicity_violations`
- **`deterministic_intrinsic.py`** — `compute_h_lambda_c`, `compute_g_intrinsic`, `compute_mu_intrinsic`, `compute_phi_intrinsic`
- **`stabilizer_solver.py`** — `solve_stabilizer_gamma`, `compute_varsigma`, `validate_stabilizer`, `asymptotic_varsigma`
- **`gaussian_convolution.py`** — `compute_interval_covariance`, `sample_gaussian_increment`, `compute_future_covariance`
- **`simulate_svie.py`** — `simulate_paths_transformed`, `simulate_coupled_paths`
- **`covariance_limit.py`** — `compute_limiting_covariance`, `compute_empirical_covariance`, `covariance_convergence_table`
