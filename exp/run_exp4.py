"""
Experiment 4: Gaussian Type-II fake stationarity and marginal invariance.

Validates: if the process is fake-stationary with constant sigma and Gaussian
initial law, the one-dimensional marginal X_t ~ N(m0, v0) for all t.
"""
import matplotlib
matplotlib.use("Agg")

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from deterministic_kernels import (
    kernel_gamma,
    f_gamma_laplace_inversion,
    R_from_f,
)
from stabilizer_solver import (
    solve_stabilizer_gamma,
    compute_varsigma,
)
from simulate_svie import simulate_paths_transformed

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Parameters
ALPHA = 0.9
RHO = 1.2
LAMBDA_ = 0.2
SIGMA = 0.5          # constant volatility
C = 0.36             # c * sigma^2 = v0
V0 = C * SIGMA ** 2  # = 0.09
M0 = 10.0
MU0 = LAMBDA_ * M0   # = 2.0
T = 2.0
N = 800
M_PATHS = 5000
SEED = 42


def run_experiment4() -> None:
    """Run Exp 4: Gaussian Type-II marginal invariance."""
    print("=== EXP 4: Gaussian Type-II Fake Stationarity ===")
    print(f"alpha={ALPHA}, rho={RHO}, lambda={LAMBDA_}, sigma={SIGMA}")
    print(f"c={C}, v0={V0}, m0={M0}, T={T}, N={N}, M={M_PATHS}")

    t_grid = np.linspace(0.0, T, N + 1)
    dt = T / N

    # Deterministic objects
    print("\nComputing deterministic objects...")
    K = kernel_gamma(ALPHA, RHO, t_grid)
    f = f_gamma_laplace_inversion(ALPHA, RHO, LAMBDA_, t_grid)
    R = R_from_f(f, t_grid)

    # Solve stabilizer (constant sigma => varsigma solves same equation)
    print("Solving stabilizer...")
    varsigma2, _ = solve_stabilizer_gamma(ALPHA, RHO, LAMBDA_, C, t_grid, f, R)
    varsigma = compute_varsigma(varsigma2)
    print(f"  varsigma[0]={varsigma[0]:.6f}, varsigma[-1]={varsigma[-1]:.6f}")

    # Constant volatility function
    def sigma_func(x: np.ndarray) -> np.ndarray:
        return SIGMA * np.ones_like(x)

    # Monte Carlo
    print(f"\nSimulating {M_PATHS} paths...")
    rng = np.random.default_rng(SEED)
    X0_samples = rng.normal(M0, np.sqrt(V0), size=M_PATHS)
    mu_arr = np.full(N + 1, MU0)
    phi_arr = np.ones(N + 1)

    results = simulate_paths_transformed(
        f_lambda=f,
        R_lambda=R,
        t_grid=t_grid,
        sigma_func=sigma_func,
        mu_func=mu_arr,
        phi_func=phi_arr,
        varsigma=varsigma,
        m0=M0,
        X0_samples=X0_samples,
        mechanism="stabilized",
        lambda_=LAMBDA_,
        batch_size=1000,
        seed=SEED,
    )

    X_paths = results["X"]   # shape (N+1, M)
    mean_t = results["mean"]
    var_t = results["variance"]

    # Selected times for marginal diagnostics
    selected_fracs = [0.0, 0.25, 0.5, 0.75, 1.0]
    selected_idx = [int(frac * N) for frac in selected_fracs]

    print("\n=== EXP 4 MARGINAL DIAGNOSTICS ===")
    print(f"{'t':>6} {'mean':>8} {'var':>8} {'skew':>8} {'kurt':>8} {'KS-stat':>10} {'KS-pval':>10}")

    metrics_rows = []
    for idx, frac in zip(selected_idx, selected_fracs):
        t_val = t_grid[idx]
        X_t = X_paths[idx]
        m_hat = np.mean(X_t)
        v_hat = np.var(X_t)
        sk = stats.skew(X_t)
        ku = stats.kurtosis(X_t, fisher=True)  # excess kurtosis
        ks_stat, ks_pval = stats.kstest(X_t, "norm", args=(M0, np.sqrt(V0)))
        print(f"{t_val:>6.2f} {m_hat:>8.4f} {v_hat:>8.5f} {sk:>8.4f} {ku:>8.4f} "
              f"{ks_stat:>10.4f} {ks_pval:>10.4f}")
        metrics_rows.append({
            "t": t_val, "mean": m_hat, "var": v_hat,
            "skew": sk, "kurt": ku, "ks_stat": ks_stat, "ks_pval": ks_pval,
        })

    # Plot 1: Histograms at 3 selected times
    diag_idx = [selected_idx[1], selected_idx[2], selected_idx[4]]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    x_plot = np.linspace(M0 - 5 * np.sqrt(V0), M0 + 5 * np.sqrt(V0), 300)
    gauss_pdf = stats.norm.pdf(x_plot, M0, np.sqrt(V0))
    for i, (ax, idx) in enumerate(zip(axes, diag_idx)):
        t_val = t_grid[idx]
        X_t = X_paths[idx]
        ax.hist(X_t, bins=50, density=True, alpha=0.6, label="Empirical")
        ax.plot(x_plot, gauss_pdf, "r-", label=f"N({M0},{V0:.3f})")
        ax.set_title(f"t={t_val:.2f}")
        ax.set_xlabel("X_t")
        ax.legend(fontsize=8)
    fig.suptitle(f"Exp 4: Marginal densities (M={M_PATHS})")
    fig.savefig(os.path.join(RESULTS_DIR, "exp4_marginals.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Mean and variance over time
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(t_grid, mean_t)
    axes[0].axhline(M0, color="r", linestyle="--", label=f"m0={M0}")
    axes[0].set_title("E[X_t] over time")
    axes[0].set_xlabel("t")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(t_grid, var_t)
    axes[1].axhline(V0, color="r", linestyle="--", label=f"v0={V0}")
    axes[1].set_title("Var(X_t) over time")
    axes[1].set_xlabel("t")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.suptitle(f"Exp 4: Gaussian Type-II Marginal Invariance (M={M_PATHS})")
    fig.savefig(os.path.join(RESULTS_DIR, "exp4_moments.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    mean_err = np.max(np.abs(mean_t - M0))
    var_err = np.max(np.abs(var_t - V0))
    print(f"\nmax|E[X_t]-m0| = {mean_err:.4f}")
    print(f"max|Var(X_t)-v0| = {var_err:.4f}")
    print("Saved: exp4_marginals.png, exp4_moments.png")


if __name__ == "__main__":
    run_experiment4()
