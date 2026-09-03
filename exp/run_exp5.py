"""
Experiment 5: Long-run confluence under same-noise coupling in the fractional case.

Tests whether solutions started from different initial conditions but driven by
the SAME Brownian path converge (d_2(t) -> 0) when ell_infty = 0.

NOTE: The exact tanh-based diffusion from the paper is ambiguous; this
experiment uses the bounded Lipschitz diffusion sigma(x) = 0.5 + 0.1*tanh(x-10)
as a supplementary confluence test. Results are clearly labeled as such.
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
)
from simulate_svie import simulate_coupled_paths

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Parameters
ALPHA = 0.9
RHO = 0.0      # fractional case: ell_infty = 0 => confluence expected
LAMBDA_ = 0.2
T = 20.0       # reduced from 50 for tractability
N = 2000
M_PATHS = 500  # paired coupled paths
SEED = 42

# Initial conditions (deterministic starting points)
X0_VAL_1 = 9.5
X0_VAL_2 = 10.5


def run_experiment5() -> None:
    """Run Exp 5: same-noise coupling confluence."""
    print("=== EXP 5: Long-Run Confluence (Supplementary Mode) ===")
    print(f"alpha={ALPHA}, rho={RHO}, lambda={LAMBDA_}, T={T}, N={N}, M={M_PATHS}")
    print("NOTE: Using bounded Lipschitz diffusion sigma(x)=0.5+0.1*tanh(x-10)")
    print("      This is a supplementary confluence test; exact paper figure uses")
    print("      an ambiguous tanh-based diffusion requiring an external reference.\n")

    t_grid = np.linspace(0.0, T, N + 1)
    dt = T / N

    # Deterministic objects
    print("Computing f, R for fractional kernel (rho=0)...")
    K = kernel_gamma(ALPHA, RHO, t_grid)
    f = f_gamma_laplace_inversion(ALPHA, RHO, LAMBDA_, t_grid)
    R = R_from_f(f, t_grid)
    print(f"  R[0]={R[0]:.6f}, R[-1]={R[-1]:.6f} (-> 0 for rho=0, ell_infty=0)")

    # No stabilizer needed for confluence test;
    # use varsigma=1 (unsuppressed fractional noise)
    varsigma = np.ones(N + 1)

    # Bounded Lipschitz diffusion
    def sigma_func(x: np.ndarray) -> np.ndarray:
        """Bounded Lipschitz diffusion: sigma(x) = 0.5 + 0.1*tanh(x - 10)."""
        return 0.5 + 0.1 * np.tanh(x - 10.0)

    # Initial conditions: arrays of shape (M,)
    X0_1 = np.full(M_PATHS, X0_VAL_1)
    X0_2 = np.full(M_PATHS, X0_VAL_2)
    initial_gap = abs(X0_VAL_2 - X0_VAL_1)
    print(f"\nInitial conditions: X0_1={X0_VAL_1}, X0_2={X0_VAL_2}")
    print(f"Initial gap = {initial_gap:.4f}")

    # Simulate coupled paths
    print(f"Simulating {M_PATHS} coupled path pairs...")
    results = simulate_coupled_paths(
        f_lambda=f,
        R_lambda=R,
        t_grid=t_grid,
        sigma_func=sigma_func,
        varsigma=varsigma,
        m0=10.0,
        X0_values=[X0_1, X0_2],
        lambda_=LAMBDA_,
        M_paths=M_PATHS,
        seed=SEED,
    )

    d2_t = results["distance_L2"]  # shape (N+1,)

    # Metrics
    initial_d2 = d2_t[0]
    final_d2 = d2_t[-1]
    ratio = final_d2 / (initial_d2 + 1e-12)
    print(f"\n=== EXP 5 METRICS ===")
    print(f"  d_2(t=0) = {initial_d2:.4f}")
    print(f"  d_2(t=T) = {final_d2:.4f}")
    print(f"  d_2(T)/d_2(0) = {ratio:.4f}")
    print(f"  Confluence observed (ratio < 0.5)? {ratio < 0.5}")

    # Plot: d_2(t) over time
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t_grid, d2_t, label="d_2(t)")
    ax.set_title(f"Exp 5: Coupled distance d_2(t) (α={ALPHA}, ρ={RHO}, M={M_PATHS})")
    ax.set_xlabel("t")
    ax.set_ylabel("(E|X_t - X'_t|^2)^{1/2}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(RESULTS_DIR, "exp5_confluence.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Semilog plot
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(t_grid, np.maximum(d2_t, 1e-10), label="d_2(t)")
    ax.set_title(f"Exp 5: Confluence (semilog), α={ALPHA}, ρ={RHO}")
    ax.set_xlabel("t")
    ax.set_ylabel("log d_2(t)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(RESULTS_DIR, "exp5_confluence_semilog.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("Saved: exp5_confluence.png, exp5_confluence_semilog.png")


if __name__ == "__main__":
    run_experiment5()
