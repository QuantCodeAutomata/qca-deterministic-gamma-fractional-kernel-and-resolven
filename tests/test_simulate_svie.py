"""
Tests for src/simulate_svie.py — simulation engine validation.
"""
import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from deterministic_kernels import (
    f_gamma_laplace_inversion,
    R_from_f,
)
from stabilizer_solver import (
    solve_stabilizer_gamma,
    compute_varsigma,
)
from simulate_svie import (
    simulate_paths_transformed,
    simulate_coupled_paths,
)


# ---------------------------------------------------------------------------
# Minimal fixture: alpha=0.9, gamma kernel, short horizon
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def simple_setup():
    alpha, rho, lambda_, c = 0.9, 1.2, 0.2, 0.31635
    m0 = 10.0
    T, N, M = 1.0, 50, 200
    t_grid = np.linspace(0.0, T, N + 1)
    f = f_gamma_laplace_inversion(alpha, rho, lambda_, t_grid)
    R = R_from_f(f, t_grid)
    varsigma2, _ = solve_stabilizer_gamma(alpha, rho, lambda_, c, t_grid, f, R)
    varsigma = compute_varsigma(varsigma2)
    rng = np.random.default_rng(0)
    X0 = rng.normal(m0, 0.3, size=M)
    mu_arr = np.full(N + 1, lambda_ * m0)
    phi_arr = np.ones(N + 1)
    sigma_func = lambda x: np.sqrt(np.maximum(0.25 + 0.384 * (x - m0) ** 2, 1e-12))
    return dict(
        f=f, R=R, t_grid=t_grid, sigma_func=sigma_func,
        mu_arr=mu_arr, phi_arr=phi_arr, varsigma=varsigma,
        m0=m0, X0=X0, N=N, M=M, lambda_=lambda_,
    )


# ---------------------------------------------------------------------------
# simulate_paths_transformed — stabilized
# ---------------------------------------------------------------------------

class TestSimulatePathsTransformed:
    def test_output_keys_present(self, simple_setup):
        s = simple_setup
        res = simulate_paths_transformed(
            s["f"], s["R"], s["t_grid"], s["sigma_func"],
            s["mu_arr"], s["phi_arr"], s["varsigma"],
            s["m0"], s["X0"], "stabilized", s["lambda_"],
            batch_size=100, seed=0,
        )
        for key in ("X", "mean", "variance", "sigma2_mean"):
            assert key in res, f"Missing key: {key}"

    def test_X_shape(self, simple_setup):
        s = simple_setup
        res = simulate_paths_transformed(
            s["f"], s["R"], s["t_grid"], s["sigma_func"],
            s["mu_arr"], s["phi_arr"], s["varsigma"],
            s["m0"], s["X0"], "stabilized", s["lambda_"],
            batch_size=100, seed=0,
        )
        assert res["X"].shape == (s["N"] + 1, s["M"])

    def test_initial_values_preserved(self, simple_setup):
        """X[0, :] should equal X0_samples."""
        s = simple_setup
        res = simulate_paths_transformed(
            s["f"], s["R"], s["t_grid"], s["sigma_func"],
            s["mu_arr"], s["phi_arr"], s["varsigma"],
            s["m0"], s["X0"], "stabilized", s["lambda_"],
            batch_size=100, seed=0,
        )
        np.testing.assert_allclose(res["X"][0], s["X0"], rtol=1e-12)

    def test_finite_paths(self, simple_setup):
        """All path values must be finite."""
        s = simple_setup
        res = simulate_paths_transformed(
            s["f"], s["R"], s["t_grid"], s["sigma_func"],
            s["mu_arr"], s["phi_arr"], s["varsigma"],
            s["m0"], s["X0"], "stabilized", s["lambda_"],
            batch_size=100, seed=0,
        )
        assert np.all(np.isfinite(res["X"]))

    def test_mean_shape(self, simple_setup):
        s = simple_setup
        res = simulate_paths_transformed(
            s["f"], s["R"], s["t_grid"], s["sigma_func"],
            s["mu_arr"], s["phi_arr"], s["varsigma"],
            s["m0"], s["X0"], "stabilized", s["lambda_"],
            batch_size=100, seed=0,
        )
        assert res["mean"].shape == (s["N"] + 1,)

    def test_variance_nonneg(self, simple_setup):
        """Variance estimates should be >= 0."""
        s = simple_setup
        res = simulate_paths_transformed(
            s["f"], s["R"], s["t_grid"], s["sigma_func"],
            s["mu_arr"], s["phi_arr"], s["varsigma"],
            s["m0"], s["X0"], "stabilized", s["lambda_"],
            batch_size=100, seed=0,
        )
        assert np.all(res["variance"] >= -1e-10)

    def test_invalid_mechanism_raises(self, simple_setup):
        s = simple_setup
        with pytest.raises(ValueError, match="mechanism"):
            simulate_paths_transformed(
                s["f"], s["R"], s["t_grid"], s["sigma_func"],
                s["mu_arr"], s["phi_arr"], s["varsigma"],
                s["m0"], s["X0"], "invalid", s["lambda_"],
            )

    def test_constant_sigma_stationary_mean(self):
        """Linear SVIE with constant sigma and stabilized mechanism should keep mean near m0."""
        alpha, rho, lambda_, c = 0.9, 1.2, 0.2, 0.36
        m0, sigma_val = 10.0, 0.5
        v0 = c * sigma_val ** 2
        T, N, M = 1.0, 80, 500
        t_grid = np.linspace(0.0, T, N + 1)
        f = f_gamma_laplace_inversion(alpha, rho, lambda_, t_grid)
        R = R_from_f(f, t_grid)
        varsigma2, _ = solve_stabilizer_gamma(alpha, rho, lambda_, c, t_grid, f, R)
        varsigma = compute_varsigma(varsigma2)
        rng = np.random.default_rng(42)
        X0 = rng.normal(m0, np.sqrt(v0), size=M)
        mu_arr = np.full(N + 1, lambda_ * m0)
        phi_arr = np.ones(N + 1)
        sigma_func = lambda x: sigma_val * np.ones_like(x)
        res = simulate_paths_transformed(
            f, R, t_grid, sigma_func, mu_arr, phi_arr, varsigma,
            m0, X0, "stabilized", lambda_, batch_size=500, seed=42,
        )
        mean_err = np.max(np.abs(res["mean"] - m0))
        assert mean_err < 1.5, f"max|E[X_t]-m0| = {mean_err:.4f}"


# ---------------------------------------------------------------------------
# simulate_coupled_paths
# ---------------------------------------------------------------------------

class TestSimulateCoupledPaths:
    def test_distance_zero_same_initial(self, simple_setup):
        """Same initial conditions with same noise => distance = 0."""
        s = simple_setup
        X0_const = 10.0
        res = simulate_coupled_paths(
            s["f"], s["R"], s["t_grid"], s["sigma_func"],
            s["varsigma"], s["m0"],
            X0_values=[X0_const, X0_const],
            lambda_=s["lambda_"], M_paths=50, seed=7,
        )
        np.testing.assert_allclose(res["distance_L2"], 0.0, atol=1e-12)

    def test_distance_positive_different_initial(self, simple_setup):
        """Different initial conditions => positive distance at t=0."""
        s = simple_setup
        res = simulate_coupled_paths(
            s["f"], s["R"], s["t_grid"], s["sigma_func"],
            s["varsigma"], s["m0"],
            X0_values=[9.5, 10.5],
            lambda_=s["lambda_"], M_paths=50, seed=7,
        )
        assert res["distance_L2"][0] > 0.0

    def test_output_shape(self, simple_setup):
        """distance_L2 should have length N+1."""
        s = simple_setup
        res = simulate_coupled_paths(
            s["f"], s["R"], s["t_grid"], s["sigma_func"],
            s["varsigma"], s["m0"],
            X0_values=[9.5, 10.5],
            lambda_=s["lambda_"], M_paths=50, seed=7,
        )
        assert len(res["distance_L2"]) == s["N"] + 1

    def test_X_list_length(self, simple_setup):
        """X_list should have one entry per initial condition."""
        s = simple_setup
        res = simulate_coupled_paths(
            s["f"], s["R"], s["t_grid"], s["sigma_func"],
            s["varsigma"], s["m0"],
            X0_values=[9.0, 10.0, 11.0],
            lambda_=s["lambda_"], M_paths=50, seed=7,
        )
        assert len(res["X_list"]) == 3
