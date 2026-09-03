"""
Experiment 1: Deterministic gamma/fractional kernel and resolvent diagnostics.

Validates the analytical/numerical building blocks:
  K_{alpha,rho}(t), resolvent R_lambda, density f_lambda.
"""
import matplotlib
matplotlib.use("Agg")

import sys
import os
import time
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from deterministic_kernels import (
    kernel_gamma,
    f_gamma_laplace_inversion,
    R_from_f,
    asymptotic_level,
    validate_resolvent_identity,
    monotonicity_violations,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Parameters
LAMBDA_ = 0.2
ALPHAS = [0.7, 0.9]          # representative rough-regime values
RHOS = [0.0, 0.4]
T = 10.0
N = 500                      # keep tractable for mpmath inversion

metrics_rows = []


def run_experiment1() -> None:
    """Run all diagnostics for Exp 1 and produce figures."""
    # Store curves for plotting
    curves = {rho: {} for rho in RHOS}

    for alpha in ALPHAS:
        for rho in RHOS:
            print(f"\n--- alpha={alpha}, rho={rho} ---")
            t0 = time.time()

            t_grid = np.linspace(0.0, T, N + 1)
            K = kernel_gamma(alpha, rho, t_grid)
            f = f_gamma_laplace_inversion(alpha, rho, LAMBDA_, t_grid)
            R = R_from_f(f, t_grid)
            a = asymptotic_level(alpha, rho, LAMBDA_)

            # Validation checks
            r0 = R[0]
            mono_viol = monotonicity_violations(R)
            min_f = float(np.min(f))
            residual = validate_resolvent_identity(K, f, t_grid, LAMBDA_)
            max_resid = float(np.max(np.abs(residual[1:])))   # skip t=0
            asym_err = float(abs(R[-1] - a)) if rho > 0 else float("nan")

            elapsed = time.time() - t0
            print(f"  R[0]={r0:.6f}, mono_violations={mono_viol}, "
                  f"min(f)={min_f:.4e}, max|residual|={max_resid:.4e}, "
                  f"|R[-1]-a|={asym_err}, elapsed={elapsed:.1f}s")

            metrics_rows.append({
                "alpha": alpha, "rho": rho,
                "R0": r0, "mono_violations": mono_viol,
                "min_f": min_f, "max_resid": max_resid,
                "asym_err": asym_err,
            })

            curves[rho][(alpha, "f")] = f
            curves[rho][(alpha, "R")] = R

    t_grid = np.linspace(0.0, T, N + 1)

    # ---- Plots ----
    for rho in RHOS:
        # R_lambda
        fig, ax = plt.subplots(figsize=(7, 4))
        for alpha in ALPHAS:
            R = curves[rho].get((alpha, "R"))
            if R is not None:
                ax.plot(t_grid, R, label=f"α={alpha}")
        ax.set_title(f"Resolvent R_λ(t), ρ={rho}, λ={LAMBDA_}")
        ax.set_xlabel("t")
        ax.set_ylabel("R_λ(t)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        if rho > 0:
            # Draw asymptotic levels
            for alpha in ALPHAS:
                a = asymptotic_level(alpha, rho, LAMBDA_)
                ax.axhline(a, color="gray", linestyle="--", linewidth=0.8)
        fname = f"exp1_R_rho{str(rho).replace('.','')}.png"
        fig.savefig(os.path.join(RESULTS_DIR, fname), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {fname}")

        # f_lambda
        fig, ax = plt.subplots(figsize=(7, 4))
        for alpha in ALPHAS:
            f = curves[rho].get((alpha, "f"))
            if f is not None:
                ax.plot(t_grid, f, label=f"α={alpha}")
        ax.set_title(f"Density f_λ(t), ρ={rho}, λ={LAMBDA_}")
        ax.set_xlabel("t")
        ax.set_ylabel("f_λ(t)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fname = f"exp1_f_rho{str(rho).replace('.','')}.png"
        fig.savefig(os.path.join(RESULTS_DIR, fname), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {fname}")

    # Print metrics table
    print("\n=== EXP 1 METRICS TABLE ===")
    print(f"{'alpha':>6} {'rho':>5} {'R[0]':>8} {'mono_viol':>10} "
          f"{'min_f':>12} {'max_resid':>12} {'asym_err':>12}")
    for row in metrics_rows:
        ae = f"{row['asym_err']:.4e}" if not np.isnan(row['asym_err']) else "N/A"
        print(f"{row['alpha']:>6.1f} {row['rho']:>5.1f} {row['R0']:>8.6f} "
              f"{row['mono_violations']:>10d} {row['min_f']:>12.4e} "
              f"{row['max_resid']:>12.4e} {ae:>12}")


if __name__ == "__main__":
    run_experiment1()
