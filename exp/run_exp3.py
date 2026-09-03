"""
Experiment 3: Stabilized fake stationarity with gamma kernel and quadratic diffusion.

Validates the stabilized mechanism: constant mu, phi=1, and deterministic
stabilizer varsigma(t) solving the Volterra equation.
Two scenarios: alpha=0.6 and alpha=0.9, rho=1.2.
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
    validate_stabilizer,
    asymptotic_varsigma,
)
from simulate_svie import simulate_paths_transformed

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Common parameters
MU0 = 2.0
LAMBDA_ = 0.2
M0 = MU0 / LAMBDA_          # = 10
RHO = 1.2
KAPPA0 = 0.25
KAPPA1 = 0.0
KAPPA2 = 0.384
V0 = 0.09
# Recover c exactly from v0 = c*kappa0/(1 - c*kappa2)
# => c*(kappa0 + v0*kappa2) = v0 => c = v0 / (kappa0 + v0*kappa2)
C = V0 / (KAPPA0 + V0 * KAPPA2)
print(f"Recovered c = {C:.6f}")

SCENARIOS = [
    {"alpha": 0.6, "T": 1.0, "N": 800, "M": 3000},
    {"alpha": 0.9, "T": 1.0, "N": 800, "M": 3000},
]
SEED = 42


def run_scenario(alpha: float, T: float, N: int, M: int) -> None:
    """Run one stabilized scenario for a given alpha."""
    print(f"\n=== Scenario: alpha={alpha}, T={T}, N={N}, M={M} ===")
    t_grid = np.linspace(0.0, T, N + 1)
    dt = T / N

    # Deterministic objects
    print("  Computing kernel, f, R ...")
    K = kernel_gamma(alpha, RHO, t_grid)
    f = f_gamma_laplace_inversion(alpha, RHO, LAMBDA_, t_grid)
    R = R_from_f(f, t_grid)

    a = asymptotic_level(alpha, RHO, LAMBDA_)
    print(f"  Asymptotic level a = {a:.6f}, R[-1] = {R[-1]:.6f}, |R[-1]-a| = {abs(R[-1]-a):.4e}")

    # Solve stabilizer
    print("  Solving varsigma ...")
    varsigma2, residuals = solve_stabilizer_gamma(alpha, RHO, LAMBDA_, C, t_grid, f, R)
    varsigma = compute_varsigma(varsigma2)
    print(f"  varsigma[0]={varsigma[0]:.6f}, varsigma[-1]={varsigma[-1]:.6f}")

    # Validate
    val = validate_stabilizer(varsigma2, f, t_grid, LAMBDA_, C, R)
    print(f"  Validation: max_residual={val['max_residual']:.4e}, "
          f"min_varsigma2={val['min_varsigma2']:.4e}, "
          f"is_nondecreasing={val['is_nondecreasing']}, "
          f"is_concave={val['is_concave']}")

    # Theoretical asymptotic varsigma
    vs_infty = asymptotic_varsigma(C, LAMBDA_, f, dt)
    print(f"  varsigma_infty = {vs_infty:.6f}")

    # Diffusion function
    def sigma_func(x: np.ndarray) -> np.ndarray:
        return np.sqrt(np.maximum(KAPPA0 + KAPPA2 * (x - M0) ** 2, 1e-12))

    # Admissibility check
    admissible = C * KAPPA2 < 1.0
    print(f"  c*kappa2 = {C*KAPPA2:.4f} < 1? {admissible}")

    # Theoretical target for E[sigma^2(X_t)]
    sigma0_bar2 = KAPPA0 / (1.0 - C * KAPPA2)
    print(f"  Theoretical E[sigma^2(X_t)] target = {sigma0_bar2:.6f}")

    # Monte Carlo simulation
    print(f"  Simulating {M} paths ...")
    rng = np.random.default_rng(SEED)
    X0_samples = rng.normal(M0, np.sqrt(V0), size=M)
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
    mean_t = results["mean"]
    var_t = results["variance"]
    sigma2_mean_t = results["sigma2_mean"]

    std_t = np.sqrt(np.maximum(var_t, 0))
    target_std = np.sqrt(V0)

    # Metrics
    mean_err = np.max(np.abs(mean_t - M0))
    std_err = np.max(np.abs(std_t - target_std))
    sigma2_err = np.abs(sigma2_mean_t[-1] - sigma0_bar2)
    print(f"\n  METRICS:")
    print(f"    max|E[X_t]-m0| = {mean_err:.4f}")
    print(f"    max|Std(X_t)-0.3| = {std_err:.4f}")
    print(f"    |E[sigma^2(X_T)] - target| = {sigma2_err:.4f}")
    print(f"    max stabilizer residual = {val['max_residual']:.4e}")

    # Plots
    alpha_str = f"{alpha:.1f}".replace(".", "")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_grid, varsigma, label="ς(t)")
    ax.set_title(f"Stabilizer ς(t), α={alpha}, ρ={RHO}")
    ax.set_xlabel("t")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(RESULTS_DIR, f"exp3_varsigma_alpha{alpha_str}.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_grid, std_t, label="Std(X_t) MC")
    ax.axhline(target_std, color="r", linestyle="--", label=f"Target {target_std:.2f}")
    ax.set_title(f"Std(X_t), α={alpha}, ρ={RHO} (M={M})")
    ax.set_xlabel("t")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(RESULTS_DIR, f"exp3_std_alpha{alpha_str}.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_grid, sigma2_mean_t, label="E[σ²(X_t)] MC")
    ax.axhline(sigma0_bar2, color="r", linestyle="--", label=f"Target {sigma0_bar2:.4f}")
    ax.set_title(f"E[σ²(X_t)], α={alpha}, ρ={RHO} (M={M})")
    ax.set_xlabel("t")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(RESULTS_DIR, f"exp3_esigma2_alpha{alpha_str}.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"  Saved plots for alpha={alpha}")
    return {
        "alpha": alpha,
        "mean_err": mean_err,
        "std_err": std_err,
        "sigma2_err": sigma2_err,
        "max_resid": val["max_residual"],
        "is_nondecreasing": val["is_nondecreasing"],
        "is_concave": val["is_concave"],
        "min_varsigma2": val["min_varsigma2"],
    }


def run_experiment3() -> None:
    """Run both scenarios."""
    all_metrics = []
    for sc in SCENARIOS:
        m = run_scenario(sc["alpha"], sc["T"], sc["N"], sc["M"])
        if m:
            all_metrics.append(m)

    print("\n=== EXP 3 SUMMARY TABLE ===")
    print(f"{'alpha':>6} {'max|E-m0|':>12} {'max|Std-0.3|':>14} "
          f"{'|Esig2-tgt|':>14} {'max_resid':>12} {'nondecr':>8} {'concave':>8}")
    for row in all_metrics:
        print(f"{row['alpha']:>6.1f} {row['mean_err']:>12.4f} {row['std_err']:>14.4f} "
              f"{row['sigma2_err']:>14.4f} {row['max_resid']:>12.4e} "
              f"{str(row['is_nondecreasing']):>8} {str(row['is_concave']):>8}")


if __name__ == "__main__":
    run_experiment3()
