"""
Experiment 2: Intrinsic fake stationarity with autonomous quadratic diffusion.

Reproduces the intrinsic Type-I fake-stationarity construction:
  fractional kernel rho=0, H=0.4 (alpha=0.9), lambda=0.2, m0=10, v0=0.09.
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
from deterministic_intrinsic import (
    compute_h_lambda_c,
    compute_g_intrinsic,
    compute_mu_intrinsic,
    compute_phi_intrinsic,
    compute_g0_transformed,
)
from simulate_svie import simulate_paths_transformed

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Paper parameters
ALPHA = 0.9
RHO = 0.0
LAMBDA_ = 0.2
M0 = 10.0
V0 = 0.09
C = 1.95356
KAPPA0 = 0.01151
KAPPA1 = 0.0
KAPPA2 = 0.384
T = 1.5
N = 800
M_PATHS = 2000         # reduced from 160000 for tractability
SEED = 42


def run_experiment2() -> None:
    """Run Experiment 2: intrinsic fake stationarity."""
    print("=== EXP 2: Intrinsic Fake Stationarity ===")
    print(f"alpha={ALPHA}, rho={RHO}, lambda={LAMBDA_}, m0={M0}, v0={V0}")
    print(f"c={C}, kappa0={KAPPA0}, kappa2={KAPPA2}")
    print(f"T={T}, N={N}, M={M_PATHS} (reduced from 160000)")

    t_grid = np.linspace(0.0, T, N + 1)
    dt = T / N

    # Step 1: Deterministic objects
    print("\nComputing deterministic objects...")
    K = kernel_gamma(ALPHA, RHO, t_grid)
    f = f_gamma_laplace_inversion(ALPHA, RHO, LAMBDA_, t_grid)
    R = R_from_f(f, t_grid)
    print(f"  R[0]={R[0]:.6f}, R[-1]={R[-1]:.6f}")

    # Step 2: h_{lambda,c}
    h = compute_h_lambda_c(f, t_grid, LAMBDA_, C)
    print(f"  h[0]={h[0]:.6f}, h[-1]={h[-1]:.6f}")

    # Step 3: g = lambda * m0 * (1 - h)
    g = compute_g_intrinsic(h, M0, LAMBDA_)

    # Step 4: mu intrinsic
    mu = compute_mu_intrinsic(g, f, t_grid, LAMBDA_, M0, ALPHA)
    print(f"  mu[0]={mu[0]:.6f}, mu[-1]={mu[-1]:.6f}")

    # Step 5: phi (normalised, for plotting) and g0 (resolvent convolution, for simulation)
    phi = compute_phi_intrinsic(mu, K, t_grid, LAMBDA_, M0)
    print(f"  phi[0]={phi[0]:.6f} (should be ~1), phi[-1]={phi[-1]:.6f}")

    # g0(t) = ∫₀ᵗ R_λ(t-s) μ(s) ds  — deterministic drift baseline for intrinsic simulation
    # Construction: g0(t) + m0*R(t) = m0 (fake-stationarity condition)
    g0 = compute_g0_transformed(mu, R, t_grid, LAMBDA_, M0)
    print(f"  g0[0]={g0[0]:.6f} (should be 0), g0[-1]={g0[-1]:.6f}")

    # Deterministic validation: check convolution identity
    # (f * mu)(t) ≈ lambda * m0 * (1 - h(t))
    from scipy.signal import fftconvolve
    f_conv_mu = np.array([
        np.trapz(f[k::-1] * mu[:k+1], t_grid[:k+1]) for k in range(N + 1)
    ])
    target_conv = LAMBDA_ * M0 * (1.0 - h)
    conv_err = np.max(np.abs(f_conv_mu[1:] - target_conv[1:]))
    print(f"\nDeterministic validation:")
    print(f"  phi[0]={phi[0]:.6f} (should=1.0)")
    print(f"  max|f*mu - lambda*m0*(1-h)|={conv_err:.4e}")

    # Step 6: Diffusion function sigma(x) = sqrt(kappa0 + kappa2*(x-m0)^2)
    def sigma_func(x: np.ndarray) -> np.ndarray:
        return np.sqrt(np.maximum(KAPPA0 + KAPPA2 * (x - M0) ** 2, 1e-12))

    # Check admissibility: c * kappa2 < 1
    admissible = C * KAPPA2 < 1.0
    print(f"  c*kappa2={C*KAPPA2:.4f} < 1? {admissible}")

    # Step 7: Monte Carlo simulation
    print(f"\nSimulating {M_PATHS} paths (mechanism='intrinsic')...")
    rng = np.random.default_rng(SEED)
    X0_samples = rng.normal(M0, np.sqrt(V0), size=M_PATHS)

    results = simulate_paths_transformed(
        f_lambda=f,
        R_lambda=R,
        t_grid=t_grid,
        sigma_func=sigma_func,
        mu_func=mu,
        phi_func=g0,  # g0 = ∫₀ᵗ R(t-s)μ(s)ds — resolvent baseline; see simulate_svie docstring
        varsigma=np.ones(N + 1),
        m0=M0,
        X0_samples=X0_samples,
        mechanism="intrinsic",
        lambda_=LAMBDA_,
        batch_size=500,
        seed=SEED,
    )

    mean_t = results["mean"]
    var_t = results["variance"]

    # Metrics
    mean_err = np.max(np.abs(mean_t - M0))
    var_err = np.max(np.abs(var_t - V0))
    print(f"\n=== EXP 2 METRICS ===")
    print(f"  max|E[X_t] - m0| = {mean_err:.4f}")
    print(f"  max|Var(X_t) - v0| = {var_err:.4f}")
    print(f"  phi[0] = {phi[0]:.6f}")
    print(f"  conv error = {conv_err:.4e}")

    # Step 8: Plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(t_grid, mu, label="μ(t)")
    axes[0].set_title("Intrinsic drift μ(t)")
    axes[0].set_xlabel("t")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(t_grid, phi, label="φ(t)")
    axes[1].axhline(1.0, color="r", linestyle="--", linewidth=0.8, label="1.0")
    axes[1].set_title("Intrinsic φ(t)")
    axes[1].set_xlabel("t")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.suptitle(f"Exp 2: Intrinsic fake stationarity (α={ALPHA}, ρ={RHO})")
    fig.savefig(os.path.join(RESULTS_DIR, "exp2_mu_phi.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t_grid, mean_t, label="Sample mean E[X_t]")
    ax.axhline(M0, color="r", linestyle="--", label=f"Target m0={M0}")
    ax.set_title(f"Exp 2: Sample Mean (M={M_PATHS})")
    ax.set_xlabel("t")
    ax.set_ylabel("E[X_t]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(RESULTS_DIR, "exp2_mean.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t_grid, var_t, label="Sample variance Var(X_t)")
    ax.axhline(V0, color="r", linestyle="--", label=f"Target v0={V0}")
    ax.set_title(f"Exp 2: Sample Variance (M={M_PATHS})")
    ax.set_xlabel("t")
    ax.set_ylabel("Var(X_t)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(RESULTS_DIR, "exp2_variance.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("Saved: exp2_mu_phi.png, exp2_mean.png, exp2_variance.png")


if __name__ == "__main__":
    run_experiment2()
