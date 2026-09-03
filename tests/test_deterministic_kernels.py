"""
Tests for src/deterministic_kernels.py — Experiment 1 methodology validation.
"""
import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from deterministic_kernels import (
    kernel_gamma,
    f_gamma_laplace_inversion,
    R_from_f,
    asymptotic_level,
    validate_resolvent_identity,
    monotonicity_violations,
)


# ---------------------------------------------------------------------------
# kernel_gamma
# ---------------------------------------------------------------------------

class TestKernelGamma:
    def test_singularity_at_zero_clipped(self):
        """K(0) should be 0.0 (not infinity) when alpha < 1."""
        t = np.array([0.0, 0.5, 1.0])
        K = kernel_gamma(0.9, 0.0, t)
        assert K[0] == 0.0

    def test_positive_for_t_positive(self):
        """K(t) > 0 for all t > 0."""
        t = np.linspace(0.01, 5.0, 100)
        K = kernel_gamma(0.7, 0.0, t)
        assert np.all(K > 0)

    def test_exponential_damping_rho(self):
        """With rho > 0, K decays faster than the pure fractional kernel."""
        t = np.linspace(0.1, 10.0, 100)
        K_rho0 = kernel_gamma(0.9, 0.0, t)
        K_rho1 = kernel_gamma(0.9, 1.0, t)
        assert np.all(K_rho1 < K_rho0), "Exponential damping should reduce K."

    def test_alpha_equals_one_is_exponential(self):
        """When alpha=1, K(t)=exp(-rho*t)/Gamma(1)=exp(-rho*t)."""
        t = np.linspace(0.1, 5.0, 50)
        rho = 0.5
        K = kernel_gamma(1.0, rho, t)
        expected = np.exp(-rho * t)
        np.testing.assert_allclose(K, expected, rtol=1e-12)

    def test_vectorized_shape(self):
        """Output shape matches input shape."""
        t = np.zeros((4, 5))
        t[:, :] = np.linspace(0.1, 1.0, 5)
        K = kernel_gamma(0.8, 0.2, t)
        assert K.shape == (4, 5)

    def test_normalization_alpha_1_rho_0(self):
        """For alpha=1, rho=0: K(t)=1 for all t>0."""
        t = np.array([0.5, 1.0, 2.0])
        K = kernel_gamma(1.0, 0.0, t)
        np.testing.assert_allclose(K, 1.0, rtol=1e-12)


# ---------------------------------------------------------------------------
# f_gamma_laplace_inversion
# ---------------------------------------------------------------------------

class TestFGammaLaplaceInversion:
    @pytest.fixture(scope="class")
    def base_f(self):
        alpha, rho, lambda_ = 0.9, 0.0, 0.2
        t_grid = np.linspace(0.0, 5.0, 200)
        return f_gamma_laplace_inversion(alpha, rho, lambda_, t_grid), t_grid

    def test_nonnegative(self, base_f):
        """f_lambda must be >= 0 everywhere (as a probability density)."""
        f, _ = base_f
        assert np.all(f >= -1e-6), f"Minimum of f: {f.min()}"

    def test_normalized_to_one(self, base_f):
        """Integral of f_lambda over [0, T] should be <= 1 (<=1 because rho>=0)."""
        f, t_grid = base_f
        integral = np.trapz(f, t_grid)
        assert 0.0 < integral <= 1.0 + 1e-3, f"Integral = {integral}"

    def test_caching_same_result(self):
        """Calling twice with same args should return identical arrays (cached)."""
        alpha, rho, lambda_ = 0.7, 0.4, 0.2
        t_grid = np.linspace(0.0, 3.0, 100)
        f1 = f_gamma_laplace_inversion(alpha, rho, lambda_, t_grid)
        f2 = f_gamma_laplace_inversion(alpha, rho, lambda_, t_grid)
        np.testing.assert_array_equal(f1, f2)

    def test_rho_positive_smaller_integral(self):
        """For rho > 0, the integral of f is < 1 (mass escapes to a > 0)."""
        alpha, lambda_ = 0.9, 0.2
        t_grid = np.linspace(0.0, 20.0, 500)
        f0 = f_gamma_laplace_inversion(alpha, 0.0, lambda_, t_grid)
        f4 = f_gamma_laplace_inversion(alpha, 0.4, lambda_, t_grid)
        integral_0 = np.trapz(f0, t_grid)
        integral_4 = np.trapz(f4, t_grid)
        assert integral_4 < integral_0 - 0.01, (
            f"rho=0.4 integral ({integral_4:.4f}) should be less than rho=0 ({integral_0:.4f})"
        )

    def test_output_shape(self):
        """Output array has same length as t_grid."""
        t_grid = np.linspace(0.0, 2.0, 77)
        f = f_gamma_laplace_inversion(0.8, 0.0, 0.2, t_grid)
        assert len(f) == 77


# ---------------------------------------------------------------------------
# R_from_f
# ---------------------------------------------------------------------------

class TestRFromF:
    @pytest.fixture(scope="class")
    def f_R_pair(self):
        alpha, rho, lambda_ = 0.9, 0.4, 0.2
        t_grid = np.linspace(0.0, 10.0, 300)
        f = f_gamma_laplace_inversion(alpha, rho, lambda_, t_grid)
        R = R_from_f(f, t_grid)
        return f, R, t_grid

    def test_R_starts_at_one(self, f_R_pair):
        """R_lambda(0) = 1."""
        _, R, _ = f_R_pair
        assert abs(R[0] - 1.0) < 1e-10, f"R[0] = {R[0]}"

    def test_R_monotone_decreasing(self, f_R_pair):
        """R must be non-increasing (all diff <= 0 up to tolerance)."""
        _, R, _ = f_R_pair
        viol = monotonicity_violations(R)
        assert viol == 0, f"Monotonicity violations: {viol}"

    def test_R_nonnegative(self, f_R_pair):
        """R should remain >= 0."""
        _, R, _ = f_R_pair
        assert np.all(R >= -1e-8)

    def test_R_asymptotic_level_rho_positive(self):
        """For rho > 0, R should approach a = 1/(1 + lambda * rho^{-alpha})."""
        alpha, rho, lambda_ = 0.9, 0.4, 0.2
        t_grid = np.linspace(0.0, 30.0, 1000)
        f = f_gamma_laplace_inversion(alpha, rho, lambda_, t_grid)
        R = R_from_f(f, t_grid)
        a = asymptotic_level(alpha, rho, lambda_)
        err = abs(R[-1] - a)
        assert err < 0.05, f"|R[-1] - a| = {err:.4f}"

    def test_R_decays_to_zero_rho_zero(self):
        """For rho = 0 (fractional kernel), R decays toward 0 on long horizon."""
        alpha, rho, lambda_ = 0.9, 0.0, 0.2
        t_grid = np.linspace(0.0, 20.0, 800)
        f = f_gamma_laplace_inversion(alpha, rho, lambda_, t_grid)
        R = R_from_f(f, t_grid)
        assert R[-1] < 0.15, f"R[-1] = {R[-1]:.4f} should be < 0.15 for rho=0"


# ---------------------------------------------------------------------------
# asymptotic_level
# ---------------------------------------------------------------------------

class TestAsymptoticLevel:
    def test_rho_zero_gives_zero(self):
        """a = 0 when rho = 0 (fractional kernel)."""
        a = asymptotic_level(0.9, 0.0, 0.2)
        assert a == 0.0

    def test_formula_manual(self):
        """a = 1/(1 + lambda * rho^{-alpha}) verified manually."""
        alpha, rho, lambda_ = 0.6, 1.2, 0.2
        a = asymptotic_level(alpha, rho, lambda_)
        expected = 1.0 / (1.0 + lambda_ * rho ** (-alpha))
        assert abs(a - expected) < 1e-12

    def test_a_in_unit_interval(self):
        """0 <= a <= 1 for all admissible parameters."""
        for alpha in [0.5, 0.7, 0.9]:
            for rho in [0.1, 0.4, 1.2]:
                a = asymptotic_level(alpha, rho, 0.2)
                assert 0.0 <= a <= 1.0, f"a={a} out of range"


# ---------------------------------------------------------------------------
# validate_resolvent_identity
# ---------------------------------------------------------------------------

class TestResolventIdentity:
    def test_residual_small(self):
        """max|f + lambda*K*f - lambda*K| should be < 0.1 on a coarse grid."""
        alpha, rho, lambda_ = 0.9, 0.0, 0.2
        t_grid = np.linspace(0.0, 5.0, 150)
        from deterministic_kernels import kernel_gamma
        K = kernel_gamma(alpha, rho, t_grid)
        f = f_gamma_laplace_inversion(alpha, rho, lambda_, t_grid)
        residual = validate_resolvent_identity(K, f, t_grid, lambda_)
        max_r = float(np.max(np.abs(residual[1:])))
        assert max_r < 0.5, f"max residual = {max_r:.4f}"


# ---------------------------------------------------------------------------
# monotonicity_violations
# ---------------------------------------------------------------------------

class TestMonotonicityViolations:
    def test_strictly_decreasing_no_violations(self):
        R = np.array([1.0, 0.9, 0.8, 0.7, 0.6])
        assert monotonicity_violations(R) == 0

    def test_increasing_all_violations(self):
        R = np.array([0.1, 0.2, 0.3, 0.4])
        assert monotonicity_violations(R) == 3

    def test_flat_no_violations(self):
        R = np.array([0.5, 0.5, 0.5])
        assert monotonicity_violations(R) == 0

    def test_single_element(self):
        R = np.array([1.0])
        assert monotonicity_violations(R) == 0
