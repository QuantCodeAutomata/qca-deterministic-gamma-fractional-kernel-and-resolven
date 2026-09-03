"""
Tests for src/gaussian_convolution.py — Appendix A covariance construction validation.
"""
import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gaussian_convolution import (
    compute_interval_covariance,
    sample_gaussian_increment,
    compute_future_covariance,
)


@pytest.fixture(scope="module")
def f_dummy():
    """A simple exponential-decay f_lambda approximation for testing."""
    t_grid = np.linspace(0.0, 2.0, 101)
    dt = t_grid[1] - t_grid[0]
    f = 0.2 * np.exp(-0.2 * t_grid)
    return f, t_grid, dt


# ---------------------------------------------------------------------------
# compute_interval_covariance
# ---------------------------------------------------------------------------

class TestComputeIntervalCovariance:
    def test_output_is_2x2(self, f_dummy):
        f, t_grid, dt = f_dummy
        Sigma = compute_interval_covariance(f, t_grid, l=10, dt=dt)
        assert Sigma.shape == (2, 2), f"Shape: {Sigma.shape}"

    def test_psd(self, f_dummy):
        """2x2 covariance block must be positive semi-definite."""
        f, t_grid, dt = f_dummy
        for l in [5, 20, 50]:
            Sigma = compute_interval_covariance(f, t_grid, l=l, dt=dt)
            eigvals = np.linalg.eigvalsh(Sigma)
            assert np.all(eigvals >= -1e-12), f"Negative eigenvalue at l={l}: {eigvals}"

    def test_diagonal_entries_nonneg(self, f_dummy):
        """Variances (diagonal entries) must be >= 0."""
        f, t_grid, dt = f_dummy
        Sigma = compute_interval_covariance(f, t_grid, l=15, dt=dt)
        assert Sigma[0, 0] >= -1e-12
        assert Sigma[1, 1] >= -1e-12

    def test_first_step_finite(self, f_dummy):
        """Covariance at the first step (l=0) must be finite."""
        f, t_grid, dt = f_dummy
        Sigma = compute_interval_covariance(f, t_grid, l=0, dt=dt)
        assert np.all(np.isfinite(Sigma))

    def test_symmetry(self, f_dummy):
        """Covariance block must be symmetric."""
        f, t_grid, dt = f_dummy
        Sigma = compute_interval_covariance(f, t_grid, l=30, dt=dt)
        np.testing.assert_allclose(Sigma, Sigma.T, atol=1e-14)

    def test_dw_dw_equals_dt(self, f_dummy):
        """Cov(Delta_W, Delta_W) must equal dt exactly."""
        f, t_grid, dt = f_dummy
        Sigma = compute_interval_covariance(f, t_grid, l=5, dt=dt)
        assert abs(Sigma[0, 0] - dt) < 1e-12, f"Sigma[0,0]={Sigma[0,0]}, dt={dt}"


# ---------------------------------------------------------------------------
# sample_gaussian_increment
# ---------------------------------------------------------------------------

class TestSampleGaussianIncrement:
    def test_output_shape_M(self, f_dummy):
        f, t_grid, dt = f_dummy
        M = 200
        Sigma = compute_interval_covariance(f, t_grid, l=10, dt=dt)
        samples = sample_gaussian_increment(Sigma, M=M, rng=np.random.default_rng(0))
        assert samples.shape == (M, 2), f"Expected ({M},2), got {samples.shape}"

    def test_mean_approximately_zero(self, f_dummy):
        """Samples from a zero-mean Gaussian should have near-zero sample mean."""
        f, t_grid, dt = f_dummy
        M = 5000
        Sigma = compute_interval_covariance(f, t_grid, l=20, dt=dt)
        samples = sample_gaussian_increment(Sigma, M=M, rng=np.random.default_rng(1))
        sample_mean = np.mean(samples, axis=0)   # shape (2,)
        assert np.max(np.abs(sample_mean)) < 0.1, f"Mean too large: {sample_mean}"

    def test_empirical_covariance_close(self, f_dummy):
        """Empirical covariance should match theoretical covariance block."""
        f, t_grid, dt = f_dummy
        M = 20000
        l = 25
        Sigma_theory = compute_interval_covariance(f, t_grid, l=l, dt=dt)
        samples = sample_gaussian_increment(Sigma_theory, M=M, rng=np.random.default_rng(2))
        Sigma_emp = np.cov(samples.T)
        if Sigma_theory[0, 0] > 1e-20 and Sigma_theory[1, 1] > 1e-20:
            np.testing.assert_allclose(Sigma_emp, Sigma_theory, rtol=0.1, atol=1e-8)


# ---------------------------------------------------------------------------
# compute_future_covariance
# ---------------------------------------------------------------------------

class TestComputeFutureCovariance:
    def test_returns_float(self, f_dummy):
        f, t_grid, dt = f_dummy
        val = compute_future_covariance(f, t_grid, l=5, k=10, dt=dt)
        assert isinstance(val, float)

    def test_nonneg_for_nonneg_f(self, f_dummy):
        """For non-negative f, the cross-covariance should be >= 0."""
        f, t_grid, dt = f_dummy
        val = compute_future_covariance(f, t_grid, l=5, k=20, dt=dt)
        assert val >= -1e-14, f"Negative cross-covariance: {val}"

    def test_decreases_with_distance(self, f_dummy):
        """Cross-covariance should decrease as k grows (f decays)."""
        f, t_grid, dt = f_dummy
        l = 3
        cov_near = compute_future_covariance(f, t_grid, l=l, k=l + 1, dt=dt)
        cov_far = compute_future_covariance(f, t_grid, l=l, k=l + 20, dt=dt)
        assert cov_near >= cov_far - 1e-12

    def test_k_equals_l_plus_one_is_finite(self, f_dummy):
        """Adjacent-interval cross-covariance must be finite."""
        f, t_grid, dt = f_dummy
        val = compute_future_covariance(f, t_grid, l=0, k=1, dt=dt)
        assert np.isfinite(val)
