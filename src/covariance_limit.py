"""
Theoretical limiting covariance for Experiment 6.

Computes the asymptotic covariance C_{f_lambda}(t1, t2) and compares it
against Monte Carlo empirical estimates at different shift origins.
"""

import logging
import numpy as np
from scipy.integrate import quad
from typing import Tuple, List

logger = logging.getLogger(__name__)

# Number of evaluation points for the improper-integral approximation.
_N_INTEGRAL = 2000


def compute_limiting_covariance(
    t1: float,
    t2: float,
    f_lambda: np.ndarray,
    t_grid: np.ndarray,
    varsigma_infty: float,
    lambda_: float,
    v0: float,
    c: float,
    ell_infty: float,
) -> float:
    """Compute the theoretical asymptotic covariance:
      C_{f_lambda}(t1,t2) = ell_infty^2 * v0 + (varsigma_infty^2 * v0) / (c * lambda_^2) * integral_0^inf f(t2-t1+u)*f(u) du

    Approximate the improper integral by: integral_0^U f(t2-t1+u)*f(u) du where U = 10*max(t2-t1, 1).
    Evaluate f at general u by interpolating from f_lambda values on t_grid.
    Log residual if contribution beyond U/2 is non-negligible.
    Return float.
    """
    f_lambda = np.asarray(f_lambda, dtype=np.float64)
    t_grid = np.asarray(t_grid, dtype=np.float64)

    lag = float(t2 - t1)
    U = 10.0 * max(lag, 1.0)

    u_grid = np.linspace(0.0, U, _N_INTEGRAL)

    # Evaluate f at u and at lag+u; extrapolate as 0 outside [0, T_max].
    T_max = float(t_grid[-1])
    f_u = np.where(
        (u_grid >= 0.0) & (u_grid <= T_max),
        np.interp(u_grid, t_grid, f_lambda),
        0.0,
    )
    lag_u = lag + u_grid
    f_lag_u = np.where(
        (lag_u >= 0.0) & (lag_u <= T_max),
        np.interp(lag_u, t_grid, f_lambda),
        0.0,
    )

    integral = float(np.trapz(f_lag_u * f_u, u_grid))

    # Warn if the tail contribution (u in [U/2, U]) is non-negligible.
    half_mask = u_grid >= U / 2.0
    tail_contrib = float(np.trapz((f_lag_u * f_u)[half_mask], u_grid[half_mask]))
    if integral != 0.0 and abs(tail_contrib) > 0.01 * abs(integral):
        logger.warning(
            "Tail contribution %.3e is non-negligible vs. total integral %.3e "
            "(ratio %.2f%%). Consider increasing U.",
            tail_contrib, integral, 100.0 * abs(tail_contrib) / abs(integral),
        )

    return (
        ell_infty ** 2 * v0
        + (varsigma_infty ** 2 * v0) / (c * lambda_ ** 2) * integral
    )


def compute_empirical_covariance(
    X_shifted: np.ndarray,
    t1_idx: int,
    t2_idx: int,
) -> float:
    """Compute empirical covariance Cov(X_{u+t1}, X_{u+t2}) from Monte Carlo paths.
    X_shifted is shape (n_lag+1, M) containing X values at lag times starting from some u.
    Return scalar covariance estimate.
    """
    X_shifted = np.asarray(X_shifted, dtype=np.float64)
    X1 = X_shifted[t1_idx]     # shape (M,)
    X2 = X_shifted[t2_idx]     # shape (M,)
    # np.cov returns a 2x2 matrix; off-diagonal entry is the cross-covariance.
    return float(np.cov(X1, X2)[0, 1])


def covariance_convergence_table(
    X_paths: np.ndarray,
    t_grid: np.ndarray,
    shift_origins_idx: List[int],
    lag_pairs_idx: List[Tuple[int, int]],
    f_lambda: np.ndarray,
    varsigma_infty: float,
    lambda_: float,
    v0: float,
    c: float,
    ell_infty: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """For each shift origin index u_j and each lag pair (t1_idx, t2_idx), compute empirical covariance.
    X_paths has shape (n+1, M).
    Return array of shape (len(shift_origins_idx), len(lag_pairs_idx)) with empirical covariances.
    Also return theoretical target array of shape (len(lag_pairs_idx),).
    """
    X_paths = np.asarray(X_paths, dtype=np.float64)
    t_grid = np.asarray(t_grid, dtype=np.float64)
    f_lambda = np.asarray(f_lambda, dtype=np.float64)

    n_origins = len(shift_origins_idx)
    n_lags = len(lag_pairs_idx)

    empirical = np.zeros((n_origins, n_lags), dtype=np.float64)

    for i, u_j in enumerate(shift_origins_idx):
        # X_shifted[l, :] = X_paths[u_j + l, :] for l = 0, 1, 2, ...
        X_shifted = X_paths[u_j:, :]

        for j, (t1_idx, t2_idx) in enumerate(lag_pairs_idx):
            empirical[i, j] = compute_empirical_covariance(X_shifted, t1_idx, t2_idx)

    # Theoretical covariance target for each lag pair (independent of shift origin).
    theoretical = np.zeros(n_lags, dtype=np.float64)
    for j, (t1_idx, t2_idx) in enumerate(lag_pairs_idx):
        t1 = float(t_grid[t1_idx])
        t2 = float(t_grid[t2_idx])
        theoretical[j] = compute_limiting_covariance(
            t1, t2, f_lambda, t_grid, varsigma_infty, lambda_, v0, c, ell_infty
        )

    return empirical, theoretical
