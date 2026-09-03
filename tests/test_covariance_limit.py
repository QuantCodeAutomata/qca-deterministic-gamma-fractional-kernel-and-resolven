"""
Tests for src/covariance_limit.py — Experiment 6 methodology validation.
"""
import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from deterministic_kernels import f_gamma_laplace_inversion, R_from_f, asymptotic_level
from stabilizer_solver import solve_stabilizer_gamma, compute_varsigma, asymptotic_varsigma
from covariance_limit import (
    compute_limiting_covariance,
    compute_empirical_covariance,
    covariance_convergence_table,
)


@pytest.fixture(scope="module")
def cov_setup():
    alpha, rho, lambda_, c = 0.9, 1.2, 0.2, 0.36
    sigma, m0 = 0.5, 10.0
    v0 = c * sigma ** 2
    T, N = 5.0, 200
    t_grid = np.linspace(0.0, T, N + 1)
    dt = T / N
    f = f_gamma_laplace_inversion(alpha, rho, lambda_, t_grid)
    R = R_from_f(f, t_grid)
    varsigma2, _ = solve_stabilizer_gamma(alpha, rho, lambda_, c, t_grid, f, R)
    varsigma = compute_varsigma(varsigma2)
    ell_infty = asymptotic_level(alpha, rho, lambda_)
    # Pass the correct ell_infty so varsigma_infty is calibrated for rho > 0.
    vs_infty = asymptotic_varsigma(c, lambda_, f, dt, ell_infty=ell_infty)
    return dict(
        f=f, R=R, t_grid=t_grid, dt=dt,
        ell_infty=ell_infty, varsigma_infty=vs_infty,
        lambda_=lambda_, v0=v0, c=c, m0=m0, sigma=sigma,
        N=N, T=T,
    )


class TestComputeLimitingCovariance:
    def test_returns_float(self, cov_setup):
        s = cov_setup
        val = compute_limiting_covariance(
            0.0, 0.1, s["f"], s["t_grid"],
            s["varsigma_infty"], s["lambda_"], s["v0"],
            s["c"], s["ell_infty"],
        )
        assert isinstance(val, float)

    def test_zero_lag_equals_variance(self, cov_setup):
        """C(t, t) should equal v0 (within 5%) when varsigma_infty is correctly calibrated."""
        s = cov_setup
        cov_diag = compute_limiting_covariance(
            0.0, 0.0, s["f"], s["t_grid"],
            s["varsigma_infty"], s["lambda_"], s["v0"],
            s["c"], s["ell_infty"],
        )
        # With the correct ell_infty the formula is self-consistent:
        # C(0,0) = ell_inf^2*v0 + (vsig_inf^2*v0)/(c*lam^2)*||f||_2^2 = v0
        assert cov_diag > 0.0, "C(t,t) must be positive"
        assert abs(cov_diag - s["v0"]) < 0.05 * s["v0"], (
            f"C(0,0)={cov_diag:.5f} should be within 5% of v0={s['v0']}"
        )

    def test_larger_lag_smaller_cov(self, cov_setup):
        """Cross-covariance should decrease with larger lags."""
        s = cov_setup
        cov_small = compute_limiting_covariance(
            0.0, 0.01, s["f"], s["t_grid"],
            s["varsigma_infty"], s["lambda_"], s["v0"],
            s["c"], s["ell_infty"],
        )
        cov_large = compute_limiting_covariance(
            0.0, 2.0, s["f"], s["t_grid"],
            s["varsigma_infty"], s["lambda_"], s["v0"],
            s["c"], s["ell_infty"],
        )
        # Monotone lag-covariance expected for stationary-limit kernels
        assert cov_small >= cov_large - 1e-6


class TestComputeEmpiricalCovariance:
    def test_scalar_output(self):
        rng = np.random.default_rng(0)
        X_shifted = rng.normal(10.0, 0.3, size=(10, 1000))
        cov = compute_empirical_covariance(X_shifted, 0, 5)
        assert isinstance(cov, float)

    def test_self_covariance_positive(self):
        rng = np.random.default_rng(1)
        X_shifted = rng.normal(10.0, 0.3, size=(5, 2000))
        cov = compute_empirical_covariance(X_shifted, 0, 0)
        assert cov > 0.0

    def test_zero_variance_gives_zero_cov(self):
        """Constant process => zero cross-covariance."""
        X_shifted = np.ones((5, 100)) * 10.0
        cov = compute_empirical_covariance(X_shifted, 0, 3)
        assert abs(cov) < 1e-12


class TestCovarianceConvergenceTable:
    def test_output_shapes(self, cov_setup):
        s = cov_setup
        # Build synthetic paths
        rng = np.random.default_rng(0)
        M = 300
        X_paths = rng.normal(s["m0"], np.sqrt(s["v0"]), size=(s["N"] + 1, M))
        origins = [50, 100, 150]
        lags = [(0, 1), (0, 5)]
        emp, theo = covariance_convergence_table(
            X_paths, s["t_grid"], origins, lags,
            s["f"], s["varsigma_infty"], s["lambda_"], s["v0"],
            s["c"], s["ell_infty"],
        )
        assert emp.shape == (3, 2)
        assert theo.shape == (2,)

    def test_theoretical_positive(self, cov_setup):
        """Theoretical covariances should be positive for small lags."""
        s = cov_setup
        rng = np.random.default_rng(0)
        M = 300
        X_paths = rng.normal(s["m0"], np.sqrt(s["v0"]), size=(s["N"] + 1, M))
        origins = [50, 100]
        lags = [(0, 1)]
        _, theo = covariance_convergence_table(
            X_paths, s["t_grid"], origins, lags,
            s["f"], s["varsigma_infty"], s["lambda_"], s["v0"],
            s["c"], s["ell_infty"],
        )
        assert np.all(theo > 0.0)
