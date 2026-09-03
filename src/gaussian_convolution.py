"""
Appendix A semi-integrated Euler scheme covariance construction for stochastic
Volterra integral equations (SVIEs).

At each time interval [t_l, t_{l+1}] the joint Gaussian structure of the pair
    (Delta_W_l, I_l)  where  I_l = integral_{t_l}^{t_{l+1}} f_lambda(t_{l+1}-s) dW_s
is computed analytically via Itô isometry and trapezoidal quadrature.  Cross-
covariances between I_l and the future increments
    integral_{t_l}^{t_{l+1}} f_lambda(t_k - s) dW_s   (k > l)
are likewise computed analytically.
"""

import numpy as np
import scipy.linalg

_N_SUB = 64  # interior sub-grid points used for every trapezoidal integration


def compute_interval_covariance(
    f: np.ndarray,
    t_grid: np.ndarray,
    l: int,
    dt: float,
) -> np.ndarray:
    """Compute the 2×2 exact Gaussian covariance of [Delta_W_l, I_l].

    Delta_W_l = W(t_{l+1}) - W(t_l) is the Brownian increment on [t_l, t_{l+1}].
    I_l = integral_{t_l}^{t_{l+1}} f_lambda(t_{l+1} - s) dW_s is the stochastic
    convolution increment for the current interval.

    By Itô isometry the covariance entries are:
        Cov(Delta_W, Delta_W) = dt
        Cov(Delta_W, I_l)     = integral_{t_l}^{t_{l+1}} f_lambda(t_{l+1} - s) ds
        Cov(I_l, I_l)         = integral_{t_l}^{t_{l+1}} f_lambda(t_{l+1} - s)^2 ds

    The two integrals are evaluated with the trapezoidal rule on a fine sub-grid
    of [t_l, t_{l+1}], with f_lambda interpolated from the supplied array.

    Parameters
    ----------
    f:
        Array of kernel values f_lambda(t_j) for j = 0, 1, …, n, evaluated on
        t_grid.
    t_grid:
        1-D array of time nodes [t_0, t_1, …, t_n] with t_0 = 0.
    l:
        Index of the interval; the integration is over [t_grid[l], t_grid[l+1]].
    dt:
        Uniform time step t_{l+1} - t_l.

    Returns
    -------
    np.ndarray
        Symmetric 2×2 covariance matrix of [Delta_W_l, I_l].
    """
    s_sub = np.linspace(t_grid[l], t_grid[l + 1], _N_SUB)

    # tau = t_{l+1} - s  lies in [0, dt] as s sweeps [t_l, t_{l+1}]
    tau = t_grid[l + 1] - s_sub
    f_vals = np.interp(tau, t_grid, f)

    cov_dw_dw = dt
    cov_dw_I = float(np.trapz(f_vals, s_sub))
    cov_I_I = float(np.trapz(f_vals ** 2, s_sub))

    return np.array([[cov_dw_dw, cov_dw_I],
                     [cov_dw_I, cov_I_I]])


def sample_gaussian_increment(
    cov_matrix: np.ndarray,
    M: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw M independent samples of [Delta_W_l, I_l] from N(0, cov_matrix).

    Uses the lower-triangular Cholesky factor L (so that L @ L.T = cov_matrix)
    to map i.i.d. standard-normal draws to correlated Gaussian vectors.

    Parameters
    ----------
    cov_matrix:
        2×2 positive-(semi)definite covariance matrix returned by
        ``compute_interval_covariance``.
    M:
        Number of independent realisations to draw.
    rng:
        NumPy random Generator (e.g. ``np.random.default_rng(seed)``).

    Returns
    -------
    np.ndarray
        Array of shape (M, 2) where each row is one realisation of
        [Delta_W_l, I_l].
    """
    L = scipy.linalg.cholesky(cov_matrix, lower=True)
    Z = rng.standard_normal((2, M))         # shape (2, M)
    return (L @ Z).T                         # shape (M, 2)


def compute_future_covariance(
    f: np.ndarray,
    t_grid: np.ndarray,
    l: int,
    k: int,
    dt: float,
) -> float:
    """Compute Cov(I_l, integral_{t_l}^{t_{l+1}} f_lambda(t_k - s) dW_s) for k > l.

    By Itô isometry this equals

        integral_{t_l}^{t_{l+1}} f_lambda(t_{l+1} - s) * f_lambda(t_k - s) ds

    which is evaluated with the trapezoidal rule on a fine sub-grid of
    [t_l, t_{l+1}], interpolating f_lambda from the supplied array.

    Parameters
    ----------
    f:
        Array of kernel values f_lambda(t_j) for j = 0, 1, …, n.
    t_grid:
        1-D array of time nodes [t_0, …, t_n] with t_0 = 0.
    l:
        Interval index; integration is over [t_grid[l], t_grid[l+1]].
    k:
        Future time index with k > l.
    dt:
        Uniform time step.

    Returns
    -------
    float
        The cross-covariance between I_l and the future stochastic convolution
        increment at t_k.
    """
    s_sub = np.linspace(t_grid[l], t_grid[l + 1], _N_SUB)

    # Argument for f_lambda(t_{l+1} - s): in [0, dt]
    tau_curr = t_grid[l + 1] - s_sub
    # Argument for f_lambda(t_k - s): in [(k-l-1)*dt, (k-l)*dt] ⊆ [0, T]
    tau_fut = t_grid[k] - s_sub

    f_curr = np.interp(tau_curr, t_grid, f)
    f_fut = np.interp(tau_fut, t_grid, f)

    return float(np.trapz(f_curr * f_fut, s_sub))
