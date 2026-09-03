"""
Tests for src/stabilizer_solver.py — Experiment 3 methodology validation.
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
    validate_stabilizer,
    asymptotic_varsigma,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def gamma_setup():
    """Common setup for alpha=0.9, rho=1.2 (Scenario B)."""
    alpha, rho, lambda_, c = 0.9, 1.2, 0.2, 0.31635
    T, N = 1.0, 100
    t_grid = np.linspace(0.0, T, N + 1)
    f = f_gamma_laplace_inversion(alpha, rho, lambda_, t_grid)
    R = R_from_f(f, t_grid)
    varsigma2, residuals = solve_stabilizer_gamma(
        alpha, rho, lambda_, c, t_grid, f, R
    )
    return dict(
        alpha=alpha, rho=rho, lambda_=lambda_, c=c,
        T=T, N=N, t_grid=t_grid, f=f, R=R,
        varsigma2=varsigma2, residuals=residuals,
    )


@pytest.fixture(scope="module")
def alpha06_setup():
    """Setup for alpha=0.6, rho=1.2 (Scenario A)."""
    alpha, rho, lambda_, c = 0.6, 1.2, 0.2, 0.31635
    T, N = 1.0, 100
    t_grid = np.linspace(0.0, T, N + 1)
    f = f_gamma_laplace_inversion(alpha, rho, lambda_, t_grid)
    R = R_from_f(f, t_grid)
    varsigma2, _ = solve_stabilizer_gamma(alpha, rho, lambda_, c, t_grid, f, R)
    return dict(
        alpha=alpha, rho=rho, lambda_=lambda_, c=c,
        t_grid=t_grid, f=f, R=R, varsigma2=varsigma2,
    )


# ---------------------------------------------------------------------------
# solve_stabilizer_gamma
# ---------------------------------------------------------------------------

class TestSolveStabilizerGamma:
    def test_varsigma2_starts_at_zero(self, gamma_setup):
        """varsigma^2(0) = 0 by the paper's construction."""
        assert abs(gamma_setup["varsigma2"][0]) < 1e-12

    def test_output_length_matches_grid(self, gamma_setup):
        N = gamma_setup["N"]
        assert len(gamma_setup["varsigma2"]) == N + 1

    def test_varsigma2_nonnegative(self, gamma_setup):
        """varsigma^2 >= 0 everywhere (up to numerical noise)."""
        assert np.all(gamma_setup["varsigma2"] >= -1e-6)

    def test_varsigma2_nondecreasing(self, gamma_setup):
        """varsigma^2 should be non-decreasing (paper proposition)."""
        vs2 = gamma_setup["varsigma2"]
        diffs = np.diff(vs2)
        assert np.all(diffs >= -1e-9), f"Violations: {np.sum(diffs < -1e-9)}"

    def test_residuals_small(self, gamma_setup):
        """Residuals from the Volterra equation should be small."""
        max_r = np.max(np.abs(gamma_setup["residuals"]))
        assert max_r < 0.01, f"max residual = {max_r:.4e}"

    def test_alpha06_also_nonnegative(self, alpha06_setup):
        """Scenario A (alpha=0.6) should also yield nonnegative varsigma2."""
        assert np.all(alpha06_setup["varsigma2"] >= -1e-6)


# ---------------------------------------------------------------------------
# compute_varsigma
# ---------------------------------------------------------------------------

class TestComputeVarsigma:
    def test_sqrt_of_varsigma2(self):
        vs2 = np.array([0.0, 0.01, 0.04, 0.09, 0.16])
        vs = compute_varsigma(vs2)
        expected = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
        np.testing.assert_allclose(vs, expected, atol=1e-12)

    def test_handles_small_negative_noise(self):
        """Small negative values due to floating-point should be clipped to 0."""
        vs2 = np.array([-1e-15, 0.01, -1e-14])
        vs = compute_varsigma(vs2)
        assert np.all(vs >= 0.0)

    def test_output_nonnegative(self, gamma_setup):
        vs = compute_varsigma(gamma_setup["varsigma2"])
        assert np.all(vs >= 0.0)


# ---------------------------------------------------------------------------
# validate_stabilizer
# ---------------------------------------------------------------------------

class TestValidateStabilizer:
    def test_keys_present(self, gamma_setup):
        val = validate_stabilizer(
            gamma_setup["varsigma2"],
            gamma_setup["f"],
            gamma_setup["t_grid"],
            gamma_setup["lambda_"],
            gamma_setup["c"],
            gamma_setup["R"],
        )
        assert "max_residual" in val
        assert "min_varsigma2" in val
        assert "is_nondecreasing" in val
        assert "is_concave" in val

    def test_nondecreasing_flag_true(self, gamma_setup):
        val = validate_stabilizer(
            gamma_setup["varsigma2"],
            gamma_setup["f"],
            gamma_setup["t_grid"],
            gamma_setup["lambda_"],
            gamma_setup["c"],
            gamma_setup["R"],
        )
        assert val["is_nondecreasing"] is True

    def test_min_varsigma2_nonneg(self, gamma_setup):
        val = validate_stabilizer(
            gamma_setup["varsigma2"],
            gamma_setup["f"],
            gamma_setup["t_grid"],
            gamma_setup["lambda_"],
            gamma_setup["c"],
            gamma_setup["R"],
        )
        assert val["min_varsigma2"] >= -1e-6

    def test_max_residual_acceptable(self, gamma_setup):
        """Residual should be small relative to the RHS scale c*lambda^2."""
        val = validate_stabilizer(
            gamma_setup["varsigma2"],
            gamma_setup["f"],
            gamma_setup["t_grid"],
            gamma_setup["lambda_"],
            gamma_setup["c"],
            gamma_setup["R"],
        )
        rhs_scale = gamma_setup["c"] * gamma_setup["lambda_"] ** 2
        assert val["max_residual"] < 0.5 * rhs_scale


# ---------------------------------------------------------------------------
# asymptotic_varsigma
# ---------------------------------------------------------------------------

class TestAsymptoticVarsigma:
    def test_positive_result(self, gamma_setup):
        dt = gamma_setup["t_grid"][1] - gamma_setup["t_grid"][0]
        vs_infty = asymptotic_varsigma(
            gamma_setup["c"], gamma_setup["lambda_"], gamma_setup["f"], dt
        )
        assert vs_infty > 0.0

    def test_returns_float(self, gamma_setup):
        dt = gamma_setup["t_grid"][1] - gamma_setup["t_grid"][0]
        vs_infty = asymptotic_varsigma(
            gamma_setup["c"], gamma_setup["lambda_"], gamma_setup["f"], dt
        )
        assert isinstance(vs_infty, float)

    def test_smaller_when_ell_infty_positive(self, gamma_setup):
        """varsigma_infty with ell_infty>0 must be strictly less than with ell_infty=0,
        because the factor (1 - ell_infty^2) < 1 reduces the result."""
        dt = gamma_setup["t_grid"][1] - gamma_setup["t_grid"][0]
        vs_ell0 = asymptotic_varsigma(
            gamma_setup["c"], gamma_setup["lambda_"], gamma_setup["f"], dt,
            ell_infty=0.0,
        )
        vs_ell_pos = asymptotic_varsigma(
            gamma_setup["c"], gamma_setup["lambda_"], gamma_setup["f"], dt,
            ell_infty=0.855,          # representative rho=1.2, alpha=0.9 value
        )
        assert vs_ell_pos < vs_ell0, (
            "varsigma_infty with ell_infty>0 should be smaller than with ell_infty=0"
        )

    def test_formula_ratio(self, gamma_setup):
        """varsigma_infty(ell)^2 / varsigma_infty(0)^2 == 1 - ell^2."""
        dt = gamma_setup["t_grid"][1] - gamma_setup["t_grid"][0]
        ell = 0.855
        vs0 = asymptotic_varsigma(
            gamma_setup["c"], gamma_setup["lambda_"], gamma_setup["f"], dt, ell_infty=0.0
        )
        vs_ell = asymptotic_varsigma(
            gamma_setup["c"], gamma_setup["lambda_"], gamma_setup["f"], dt, ell_infty=ell
        )
        ratio = vs_ell ** 2 / vs0 ** 2
        expected_ratio = 1.0 - ell ** 2
        assert abs(ratio - expected_ratio) < 1e-12, (
            f"ratio={ratio:.6f} != 1-ell^2={expected_ratio:.6f}"
        )
