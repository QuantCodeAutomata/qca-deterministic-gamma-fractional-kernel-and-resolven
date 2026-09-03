"""
Tests for src/deterministic_intrinsic.py — Experiment 2 methodology validation.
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
)
from deterministic_intrinsic import (
    compute_h_lambda_c,
    compute_g_intrinsic,
    compute_mu_intrinsic,
    compute_phi_intrinsic,
    compute_g0_transformed,
)

ALPHA = 0.9
RHO = 0.0
LAMBDA_ = 0.2
M0 = 10.0
C = 1.95356


@pytest.fixture(scope="module")
def base_setup():
    T, N = 1.5, 100
    t_grid = np.linspace(0.0, T, N + 1)
    K = kernel_gamma(ALPHA, RHO, t_grid)
    f = f_gamma_laplace_inversion(ALPHA, RHO, LAMBDA_, t_grid)
    R = R_from_f(f, t_grid)
    h = compute_h_lambda_c(f, t_grid, LAMBDA_, C)
    g = compute_g_intrinsic(h, M0, LAMBDA_)
    mu = compute_mu_intrinsic(g, f, t_grid, LAMBDA_, M0, ALPHA)
    phi = compute_phi_intrinsic(mu, K, t_grid, LAMBDA_, M0)
    return dict(
        T=T, N=N, t_grid=t_grid, K=K, f=f, R=R,
        h=h, g=g, mu=mu, phi=phi,
    )


class TestComputeHLambdaC:
    def test_h_starts_at_one(self, base_setup):
        """h(0) = 1."""
        assert abs(base_setup["h"][0] - 1.0) < 1e-12

    def test_h_nonnegative(self, base_setup):
        """h must remain >= 0."""
        assert np.all(base_setup["h"] >= -1e-10)

    def test_h_nonincreasing(self, base_setup):
        """h should be non-increasing since cum_int_f2 is non-decreasing."""
        h = base_setup["h"]
        diffs = np.diff(h)
        assert np.all(diffs <= 1e-9), f"Violations: {np.sum(diffs > 1e-9)}"

    def test_h_in_unit_interval(self, base_setup):
        h = base_setup["h"]
        assert np.all(h >= -1e-10) and np.all(h <= 1.0 + 1e-10)

    def test_invalid_c_raises_or_returns_zeros(self):
        """Very small c causes negative inner values; sqrt should return 0 not nan."""
        t_grid = np.linspace(0.0, 1.0, 50)
        f = f_gamma_laplace_inversion(0.9, 0.0, 0.2, t_grid)
        h = compute_h_lambda_c(f, t_grid, 0.2, 0.0001)  # very small c
        assert not np.any(np.isnan(h))


class TestComputeGIntrinsic:
    def test_g_starts_at_zero(self, base_setup):
        """g(0) = lambda * m0 * (1 - h(0)) = 0."""
        g = base_setup["g"]
        assert abs(g[0]) < 1e-12

    def test_g_nonnegative(self, base_setup):
        """g = lambda*m0*(1-h) >= 0 since h <= 1."""
        assert np.all(base_setup["g"] >= -1e-12)

    def test_g_nondecreasing(self, base_setup):
        """g should be non-decreasing as h decreases."""
        g = base_setup["g"]
        diffs = np.diff(g)
        assert np.all(diffs >= -1e-9)


class TestComputeMuIntrinsic:
    def test_mu_same_length_as_t_grid(self, base_setup):
        mu = base_setup["mu"]
        t_grid = base_setup["t_grid"]
        assert len(mu) == len(t_grid)

    def test_mu_finite(self, base_setup):
        assert np.all(np.isfinite(base_setup["mu"]))

    def test_mu_zero_at_start(self, base_setup):
        """mu[0] = g[0] = 0 (intrinsic construction starts at rest)."""
        assert abs(base_setup["mu"][0]) < 1e-10


class TestComputePhiIntrinsic:
    def test_phi_starts_at_one(self, base_setup):
        """phi(0) = 1 by definition."""
        phi = base_setup["phi"]
        assert abs(phi[0] - 1.0) < 1e-12

    def test_phi_finite(self, base_setup):
        assert np.all(np.isfinite(base_setup["phi"]))


class TestComputeG0Transformed:
    def test_output_length(self, base_setup):
        g0 = compute_g0_transformed(
            base_setup["mu"], base_setup["R"], base_setup["t_grid"], LAMBDA_, M0
        )
        assert len(g0) == len(base_setup["t_grid"])

    def test_g0_zero_at_start(self, base_setup):
        """g0(0) = 0 (no history)."""
        g0 = compute_g0_transformed(
            base_setup["mu"], base_setup["R"], base_setup["t_grid"], LAMBDA_, M0
        )
        assert abs(g0[0]) < 1e-12
