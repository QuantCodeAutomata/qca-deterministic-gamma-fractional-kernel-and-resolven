"""
Intrinsic fake-stationarity mechanism (Experiment 2).

Provides the deterministic building blocks for the intrinsic SVIE:
h_{lambda,c}, the drift g, the fractional-derivative drift mu, the baseline
phi, and the transformed right-hand-side g0.
"""

import numpy as np
from scipy.special import gamma as gamma_func
from scipy.integrate import cumulative_trapezoid
from typing import Tuple


def compute_h_lambda_c(
    f_lambda: np.ndarray,
    t_grid: np.ndarray,
    lambda_: float,
    c: float,
) -> np.ndarray:
    """Compute h_{lambda,c}(t_k) = sqrt(1 - (c*lambda^2)^{-1} * integral_0^{t_k} f^2(s) ds).
    Use cumulative_trapezoid. Return array shape (n+1,). h[0]=1.0.
    Clip interior of sqrt to max(0, ...) only if negative values are < 1e-10.
    """
    f_lambda = np.asarray(f_lambda, dtype=np.float64)
    t_grid = np.asarray(t_grid, dtype=np.float64)

    # cumulative integral of f^2; initial=0 ensures h[0]=1.
    cum_int_f2 = cumulative_trapezoid(f_lambda ** 2, t_grid, initial=0.0)
    inner = 1.0 - cum_int_f2 / (c * lambda_ ** 2)

    # Clip only values that are slightly negative due to floating-point noise.
    neg_mask = inner < 0.0
    if np.any(neg_mask & (inner >= -1e-10)):
        inner[neg_mask & (inner >= -1e-10)] = 0.0

    h = np.sqrt(np.maximum(inner, 0.0))
    h[0] = 1.0
    return h


def compute_g_intrinsic(
    h: np.ndarray,
    m0: float,
    lambda_: float,
) -> np.ndarray:
    """Compute g_{alpha,lambda}(t) = lambda * m0 * (1 - h(t)).
    Return array shape (n+1,).
    """
    return lambda_ * m0 * (1.0 - np.asarray(h, dtype=np.float64))


def compute_mu_intrinsic(
    g: np.ndarray,
    f_lambda: np.ndarray,
    t_grid: np.ndarray,
    lambda_: float,
    m0: float,
    alpha: float,
) -> np.ndarray:
    """Compute the intrinsic fake-stationary drift function mu(t) from Example 3.5(3).

    The formula is: mu(t) = g(t) + (1/lambda) * D^alpha g(t)
    where D^alpha is the Caputo fractional derivative of order alpha.

    Numerical Caputo derivative using Grunwald-Letnikov discretization:
      D^alpha g(t_k) = (1/dt^alpha) * sum_{j=0}^{k} w_j * g(t_{k-j})
    where w_j = (-1)^j * C(alpha, j) = Gamma(j-alpha) / (Gamma(-alpha) * Gamma(j+1))
    and C(alpha,0)=1, C(alpha,j) = C(alpha,j-1)*(j-1-alpha)/j

    Return array shape (n+1,). mu[0] = g[0].
    """
    g = np.asarray(g, dtype=np.float64)
    t_grid = np.asarray(t_grid, dtype=np.float64)

    n = len(t_grid) - 1
    dt = float(t_grid[1] - t_grid[0])
    dt_alpha = dt ** alpha

    # Precompute Grunwald-Letnikov weights: w_0=1, w_j = w_{j-1}*(j-1-alpha)/j.
    weights = np.zeros(n + 1, dtype=np.float64)
    weights[0] = 1.0
    for j in range(1, n + 1):
        weights[j] = weights[j - 1] * (j - 1 - alpha) / j

    D_alpha_g = np.zeros(n + 1, dtype=np.float64)
    for k in range(1, n + 1):
        # dot(weights[:k+1], g[k::-1]) = sum_{j=0}^{k} w_j * g(t_{k-j})
        D_alpha_g[k] = float(np.dot(weights[: k + 1], g[k::-1])) / dt_alpha

    mu = g + D_alpha_g / lambda_
    mu[0] = g[0]
    return mu


def compute_phi_intrinsic(
    mu: np.ndarray,
    K: np.ndarray,
    t_grid: np.ndarray,
    lambda_: float,
    m0: float,
) -> np.ndarray:
    """Compute phi(t) = 1 - lambda * integral_0^t K(t-s) * (mu(s)/(lambda*m0) - 1) ds.
    Use trapezoidal quadrature. phi[0] = 1.0.
    Return array shape (n+1,).
    """
    mu = np.asarray(mu, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    t_grid = np.asarray(t_grid, dtype=np.float64)

    n = len(t_grid) - 1
    # Integrand evaluated at each grid node: (mu(s)/(lambda_*m0) - 1)
    integrand = mu / (lambda_ * m0) - 1.0           # shape (n+1,)

    phi = np.zeros(n + 1, dtype=np.float64)
    phi[0] = 1.0

    for k in range(1, n + 1):
        # K(t_k - s) for s = t_0, t_1, ..., t_k: reverse K over [0, k].
        K_rev = K[k::-1]                             # shape (k+1,)
        conv_k = float(np.trapz(K_rev * integrand[: k + 1], t_grid[: k + 1]))
        phi[k] = 1.0 - lambda_ * conv_k

    return phi


def compute_g0_transformed(
    mu: np.ndarray,
    R: np.ndarray,
    t_grid: np.ndarray,
    lambda_: float,
    m0: float,
) -> np.ndarray:
    """Compute g0(t) = integral_0^t R(t-s) * mu(s) ds for the transformed SVIE.
    This equals phi(t) * m0 approximately. Use trapezoidal quadrature.
    Return array shape (n+1,).
    """
    mu = np.asarray(mu, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    t_grid = np.asarray(t_grid, dtype=np.float64)

    n = len(t_grid) - 1
    g0 = np.zeros(n + 1, dtype=np.float64)

    for k in range(1, n + 1):
        # R(t_k - s) for s = t_0, ..., t_k.
        R_rev = R[k::-1]                             # shape (k+1,)
        g0[k] = float(np.trapz(R_rev * mu[: k + 1], t_grid[: k + 1]))

    return g0
