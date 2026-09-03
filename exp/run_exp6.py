"""
Experiment 6: Long-run shifted covariance and weak L^2-stationary limit diagnostics.

Estimates empirical Cov(X_{u+t1}, X_{u+t2}) as shift origin u increases,
and compares to the theoretical limiting covariance C_{f_lambda}(t1,t2).
Gaussian constant-volatility case for clean validation.
"""
import matplotlib
matplotlib.use("Agg")

import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from deterministic_kernels import (
    kernel_gamma,
    f_gamma_laplace_inversion,
    R_from_f,
    asymptotic_level,
)
from stabilizer_solver import (
    solve_stabilizer_gamma,
    compute_varsigma,
    asymptotic_varsigma,
)
from covariance_limit import (
    compute_limiting_covariance,
    covariance_convergence_table,
)
from simulate_svie import simulate_paths_transformed

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Parameters
ALPHA = 0.9
RHO = 1.2
LAMBDA_ = 0.2
SIGMA = 0.5       # constant volatility
C = 0.36
V0 = C * SIGMA ** 2   # 0.09
M0 = 10.0
MU0 = LAMBDA_ * M0    # 2.0
T = 20.0
N = 2000
M_PATHS = 2000
SEED = 42


def run_experiment6() -> None:
    """Run Exp 6: long-run covariance stabilization."""
    print("=== EXP 6: Long-Run Shifted Covariance ===")
    print(f"alpha={ALPHA}, rho={RHO}, lambda={LAMBDA_}, sigma={SIGMA}")
    print(f"c={C}, v0={V0}, m0={M0}, T={T}, N={N}, M={M_PATHS}")

    t_grid = np.linspace(0.0, T, N + 1)
    dt = T / N

    # Deterministic objects
    print("\nComputing kernel, f, R...")
    K = kernel_gamma(ALPHA, RHO, t_grid)
    f = f_gamma_laplace_inversion(ALPHA, RHO, LAMBDA_, t_grid)
    R = R_from_f(f, t_grid)

    ell_infty = asymptotic_level(ALPHA, RHO, LAMBDA_)
    print(f"  ell_infty = {ell_infty:.6f}")

    # Solve stabilizer
    print("Solving stabilizer varsigma...")
    varsigma2, _ = solve_stabilizer_gamma(ALPHA, RHO, LAMBDA_, C, t_grid, f, R)
    varsigma = compute_varsigma(varsigma2)

    # Theoretical varsigma_infty — must use the correct ell_infty for rho>0.
    varsigma_infty_val = asymptotic_varsigma(C, LAMBDA_, f, dt, ell_infty=ell_infty)
    print(f"  varsigma_infty = {varsigma_infty_val:.6f}")

    # Constant volatility
    def sigma_func(x: np.ndarray) -> np.ndarray:
        return SIGMA * np.ones_like(x)

    # Simulate long paths
    print(f"\nSimulating {M_PATHS} paths over T={T}...")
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
        batch_size=500,
        seed=SEED,
    )

    X_paths = results["X"]   # shape (N+1, M)
    print(f"  Paths simulated, shape={X_paths.shape}")

    # Shift origins: increasing u_j
    shift_origins_idx = [N // 4, N // 2, 3 * N // 4]
    shift_origins_t = [t_grid[i] for i in shift_origins_idx]
    print(f"\nShift origins: {shift_origins_t}")

    # Lag pairs (in time steps)
    lag_steps = [1, 5, 10]
    lag_pairs_idx = [(0, lag) for lag in lag_steps]
    lag_pairs_t = [(0.0, lag * dt) for lag in lag_steps]
    print(f"Lag pairs (t1, t2): {lag_pairs_t}")

    # Compute covariance convergence table
    empirical_cov, theoretical_cov = covariance_convergence_table(
        X_paths=X_paths,
        t_grid=t_grid,
        shift_origins_idx=shift_origins_idx,
        lag_pairs_idx=lag_pairs_idx,
        f_lambda=f,
        varsigma_infty=varsigma_infty_val,
        lambda_=LAMBDA_,
        v0=V0,
        c=C,
        ell_infty=ell_infty,
    )

    # Print table
    print("\n=== EXP 6 COVARIANCE TABLE ===")
    print(f"{'Shift u':>10} {'Lag (t1,t2)':>20} {'Empirical Cov':>16} "
          f"{'Theoretical':>14} {'Abs Error':>12}")
    for j, u_t in enumerate(shift_origins_t):
        for k, (t1, t2) in enumerate(lag_pairs_t):
            emp = empirical_cov[j, k]
            theo = theoretical_cov[k]
            err = abs(emp - theo)
            print(f"{u_t:>10.2f} ({t1:.2f},{t2:.4f}){'':<10} "
                  f"{emp:>16.6f} {theo:>14.6f} {err:>12.6f}")

    # Plot: covariance vs shift origin for each lag pair
    fig, axes = plt.subplots(1, len(lag_steps), figsize=(14, 4))
    for k, (lag_t1, lag_t2) in enumerate(lag_pairs_t):
        ax = axes[k] if len(lag_steps) > 1 else axes
        ax.plot(shift_origins_t, empirical_cov[:, k], "o-", label="Empirical")
        ax.axhline(theoretical_cov[k], color="r", linestyle="--",
                   label=f"Theory={theoretical_cov[k]:.4f}")
        ax.set_title(f"Lag (0, {lag_t2:.4f})")
        ax.set_xlabel("Shift origin u")
        ax.set_ylabel("Cov")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"Exp 6: Shifted Covariance Convergence (α={ALPHA}, ρ={RHO})")
    fig.savefig(os.path.join(RESULTS_DIR, "exp6_cov_convergence.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\nSaved: exp6_cov_convergence.png")


if __name__ == "__main__":
    run_experiment6()
