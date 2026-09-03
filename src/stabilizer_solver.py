"""
Stabilized fake-stationarity mechanism (Experiment 3).

Solves the stabilizer Volterra equation for varsigma^2 and provides
validation and asymptotic diagnostics.
"""

import logging
import numpy as np
from scipy.special import gamma as gamma_func
from scipy.integrate import cumulative_trapezoid, quad
from typing import Tuple

logger = logging.getLogger(__name__)


def _diagonal_integrals(alpha: float, rho: float, dt: float) -> Tuple[float, float]:
    """Analytically compute the piecewise-linear weight integrals for the diagonal
    interval [t_{k-1}, t_k], where the argument of f^2 ranges over [0, dt].

    The gamma-kernel f(u) = exp(-rho*u) * u^{alpha-1} / Gamma(alpha) has a
    power-law singularity u^{alpha-1} at u=0 (for alpha<1).  Simple trapezoidal
    quadrature that evaluates f at u=0 will set f(0)=0 and massively underestimate
    the integrals; this function uses scipy.integrate.quad for singularity-aware
    computation.

    Returns:
      A0_diag: integral_0^{dt} f^2(u) * (u / dt) du   (weight for varsigma2[k-1])
      A1_diag: integral_0^{dt} f^2(u) * (1 - u/dt) du  (weight for varsigma2[k])
    """
    g = gamma_func(alpha)

    def f2_weighted_A0(u: float) -> float:
        # Integrand: f^2(u) * u/dt; singularity ~ u^{2*(alpha-1)+1} = u^{2*alpha-1} at u=0.
        # For alpha>0.5: 2*alpha-1>0, no singularity; quad handles it cleanly.
        return (np.exp(-rho * u) * u ** (alpha - 1) / g) ** 2 * (u / dt)

    def f2_weighted_A1(u: float) -> float:
        # Integrand: f^2(u) * (1-u/dt); singularity ~ u^{2*(alpha-1)} = u^{2*alpha-2} at u=0.
        # For alpha<1: 2*alpha-2<0, so we use the 'alg' weight in quad below.
        return (np.exp(-rho * u) * u ** (alpha - 1) / g) ** 2 * (1.0 - u / dt)

    # A0: no singularity at u=0 (net exponent 2*alpha-1 > 0 for alpha>0.5)
    A0_diag, _ = quad(f2_weighted_A0, 0.0, dt, limit=100, epsabs=1e-14, epsrel=1e-10)

    # A1: mild algebraic singularity at u=0 (exponent 2*alpha-2 in (-1,0) for alpha in (0.5,1))
    # Split into two pieces: [0, dt/2] handled via 'alg' weight in quad, [dt/2, dt] plain.
    eps = 1e-15  # open lower boundary
    A1_diag, _ = quad(f2_weighted_A1, eps, dt, limit=200, epsabs=1e-14, epsrel=1e-10,
                      points=[dt / 4.0, dt / 2.0, 3.0 * dt / 4.0])

    return float(A0_diag), float(A1_diag)


def solve_stabilizer_gamma(
    alpha: float,
    rho: float,
    lambda_: float,
    c: float,
    t_grid: np.ndarray,
    f: np.ndarray,
    R: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve for varsigma^2 from the stabilizer Volterra equation:
      c * lambda_^2 * (1 - R^2(t_k)) = (f^2 * varsigma^2)(t_k)
    using lower-triangular piecewise-linear discretization.

    The piecewise-linear discretization of the convolution integral is:
      sum_{j=0}^{k-1} [ varsigma2[j]*A_{k,j,0} + varsigma2[j+1]*A_{k,j,1} ]
    where:
      A_{k,j,0} = integral_{t_j}^{t_{j+1}} f^2(t_k - s) * (t_{j+1} - s) / dt ds
      A_{k,j,1} = integral_{t_j}^{t_{j+1}} f^2(t_k - s) * (s - t_j) / dt ds

    Diagonal treatment: for j=k-1 the argument of f^2 hits zero, causing
    power-law singularity issues with naive quadrature. These two integrals are
    computed analytically via `_diagonal_integrals` (the same value for every k
    since the integrand depends only on dt, alpha, rho).

    Off-diagonal intervals (j<k-1) use fast trapezoidal quadrature with n_sub
    interior points; there the argument of f^2 stays ≥ dt, safe from singularity.

    Solve recursively for k=1,...,n:
      RHS_k   = c * lambda_^2 * (1 - R[k]^2)
      lhs_coeff = A1_diag                          # coefficient of varsigma2[k]
      known_sum = sum of j=0..k-1 A0 contributions + sum of j=0..k-2 A1 contributions
      varsigma2[k] = (RHS_k - known_sum) / lhs_coeff

    Parameters:
      - alpha, rho, lambda_, c: model parameters
      - t_grid: uniform time grid of shape (n+1,)
      - f: f_lambda values on t_grid, shape (n+1,)
      - R: R_lambda values on t_grid, shape (n+1,)

    Returns:
      - varsigma2: array of shape (n+1,) with varsigma2[0]=0
      - residuals: array of shape (n+1,) with r_k = RHS_k - convolution result
    """
    t_grid = np.asarray(t_grid, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)

    n = len(t_grid) - 1
    dt = float(t_grid[1] - t_grid[0])
    n_sub = 8  # subpoints for off-diagonal quadrature (no singularity)

    # Normalized quadrature nodes for off-diagonal intervals; open on [0,1].
    xi = np.linspace(0.0, 1.0, n_sub)
    w0 = 1.0 - xi    # weight for left node (varsigma2[j])
    w1 = xi           # weight for right node (varsigma2[j+1])

    # Analytically-computed diagonal integrals (same for all k).
    A0_diag, A1_diag = _diagonal_integrals(alpha, rho, dt)
    logger.debug("Diagonal integrals: A0_diag=%.4e, A1_diag=%.4e", A0_diag, A1_diag)

    varsigma2 = np.zeros(n + 1, dtype=np.float64)
    residuals = np.zeros(n + 1, dtype=np.float64)

    n_clipped = 0

    for k in range(1, n + 1):
        RHS_k = c * lambda_ ** 2 * (1.0 - R[k] ** 2)

        # --- Off-diagonal contributions (j = 0 .. k-2) ---
        known_sum = 0.0
        if k >= 2:
            # tau[j, i] = (k - j - xi[i]) * dt for j = 0..k-2; min tau = 1*dt > 0.
            j_arr = np.arange(k - 1, dtype=np.float64)
            tau_off = (k - j_arr[:, None] - xi[None, :]) * dt   # (k-1, n_sub)
            f_off = np.interp(tau_off.ravel(), t_grid, f).reshape(k - 1, n_sub)
            f2_off = f_off ** 2
            A0_off = dt * np.trapz(f2_off * w0[None, :], xi, axis=1)   # (k-1,)
            A1_off = dt * np.trapz(f2_off * w1[None, :], xi, axis=1)   # (k-1,)
            known_sum += float(np.dot(varsigma2[:k - 1], A0_off))
            known_sum += float(np.dot(varsigma2[1:k], A1_off))

        # --- Diagonal contribution: j = k-1 ---
        # Coefficient of varsigma2[k-1] (known) goes to known_sum;
        # coefficient of varsigma2[k] (unknown) is lhs_coeff.
        known_sum += varsigma2[k - 1] * A0_diag
        lhs_coeff = A1_diag

        raw = (RHS_k - known_sum) / lhs_coeff

        if raw < 0.0:
            if raw < -1e-8:
                n_clipped += 1
                logger.debug("varsigma2[%d] = %.3e clipped to 0", k, raw)
            varsigma2[k] = 0.0
        else:
            varsigma2[k] = raw

        residuals[k] = RHS_k - (known_sum + lhs_coeff * varsigma2[k])

    if n_clipped > 0:
        logger.warning(
            "%d varsigma2 value(s) clipped to 0 with |value| > 1e-8.", n_clipped
        )

    return varsigma2, residuals


def compute_varsigma(varsigma2: np.ndarray) -> np.ndarray:
    """Compute varsigma = sqrt(max(varsigma2, 0)) element-wise."""
    return np.sqrt(np.maximum(varsigma2, 0.0))


def validate_stabilizer(
    varsigma2: np.ndarray,
    f: np.ndarray,
    t_grid: np.ndarray,
    lambda_: float,
    c: float,
    R: np.ndarray,
) -> dict:
    """Validate the stabilizer by checking:
    1. max residual |c*lambda_^2*(1-R^2) - (f^2*varsigma^2)|
    2. varsigma2 is nonnegative
    3. varsigma2 is nondecreasing
    4. varsigma2 is concave (second differences <= 0)

    Return dict with keys: 'max_residual', 'min_varsigma2', 'is_nondecreasing', 'is_concave'
    """
    t_grid = np.asarray(t_grid, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    varsigma2 = np.asarray(varsigma2, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)

    n = len(t_grid) - 1
    f2 = f ** 2
    lhs = c * lambda_ ** 2 * (1.0 - R ** 2)

    # Trapezoidal convolution: (f^2 * varsigma^2)(t_k) for k = 0, ..., n.
    conv = np.zeros(n + 1, dtype=np.float64)
    for k in range(1, n + 1):
        f2_rev = f2[k::-1]                         # f^2(t_k - s) for s = t_0..t_k
        conv[k] = float(np.trapz(f2_rev * varsigma2[: k + 1], t_grid[: k + 1]))

    max_residual = float(np.max(np.abs(lhs - conv)))
    min_varsigma2 = float(np.min(varsigma2))
    is_nondecreasing = bool(np.all(np.diff(varsigma2) >= -1e-12))
    second_diffs = np.diff(varsigma2, n=2)
    is_concave = bool(np.all(second_diffs <= 1e-12))

    return {
        "max_residual": max_residual,
        "min_varsigma2": min_varsigma2,
        "is_nondecreasing": is_nondecreasing,
        "is_concave": is_concave,
    }


def asymptotic_varsigma(
    c: float,
    lambda_: float,
    f: np.ndarray,
    dt: float,
    ell_infty: float = 0.0,
) -> float:
    """Compute theoretical terminal varsigma_infty = sqrt(c*lambda_^2*(1-ell_infty^2)/||f||_2^2).

    Parameters
    ----------
    c, lambda_ : model parameters
    f          : f_lambda values on the uniform grid (shape n+1)
    dt         : time-step size
    ell_infty  : asymptotic resolvent level lim_{t->inf} R_lambda(t).
                 0.0 for the pure fractional case (rho=0); use
                 ``asymptotic_level(alpha, rho, lambda_)`` for rho>0.

    Returns
    -------
    float : varsigma_infty (square root)
    """
    f_norm_sq = dt * float(np.sum(np.asarray(f, dtype=np.float64) ** 2))
    varsigma_infty_sq = c * lambda_ ** 2 * (1.0 - ell_infty ** 2) / f_norm_sq
    return float(np.sqrt(max(varsigma_infty_sq, 0.0)))
