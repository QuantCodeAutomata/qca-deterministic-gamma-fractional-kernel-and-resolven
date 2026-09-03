"""
Monte Carlo path simulator for stochastic Volterra integral equations (SVIEs).

Implements the semi-integrated Euler scheme (Appendix A, diagonal approximation).
The stochastic convolution increment at time t_k contributed by interval l is

    G_l(t_k) ≈ f_lambda(t_k - t_l) * Delta_W_l

where Delta_W_l ~ N(0, dt) is the Brownian increment on [t_l, t_{l+1}].
This is the standard Euler–Maruyama approximation for the kernel convolution.

Two mechanisms are supported, and **both share the same deterministic baseline**:

Stabilized
    X_t = m0 + (X0 - m0)*R_lambda(t)
          + (1/lambda_) * integral_0^t f_lambda(t-s)*varsigma(s)*sigma(X_s) dW_s

Intrinsic
    X_t = m0 + (X0 - m0)*R_lambda(t)
          + (1/lambda_) * integral_0^t f_lambda(t-s)*sigma(X_s) dW_s
    (varsigma ≡ 1; mu/phi are tuned externally to achieve constant variance)

The deterministic part m0 + (X0 - m0)*R_lambda(t) gives
    E[X_t] = m0  (since E[X0] = m0 and the stochastic integral has zero mean).
The difference between the two mechanisms is **only in varsigma**: the stabilized
mechanism uses a precomputed varsigma(t) to flatten Var(X_t), while the intrinsic
mechanism relies on a carefully chosen drift mu(t) (computed in deterministic_intrinsic)
to achieve the same effect with varsigma ≡ 1.
"""

import numpy as np
import scipy.linalg

from gaussian_convolution import (
    compute_interval_covariance,
    compute_future_covariance,
    sample_gaussian_increment,
)


def simulate_paths_transformed(
    f_lambda: np.ndarray,
    R_lambda: np.ndarray,
    t_grid: np.ndarray,
    sigma_func: callable,
    mu_func: np.ndarray,
    phi_func: np.ndarray,
    varsigma: np.ndarray,
    m0: float,
    X0_samples: np.ndarray,
    mechanism: str,
    lambda_: float,
    batch_size: int = 10000,
    seed: int = 42,
) -> dict:
    """Simulate SVIE paths with the semi-integrated Euler (diagonal) scheme.

    At each time node t_k the state is reconstructed from the full history of
    stochastic increments via the discrete convolution

        X_{t_k} = det_k
                  + (1/lambda_) * sum_{l=0}^{k-1}
                        varsigma(t_l) * sigma(X_{t_l}) * f_lambda[k-l] * DW_l

    where det_k is the deterministic part (mechanism-dependent), and DW_l is
    the Brownian increment on [t_l, t_{l+1}].

    Parameters
    ----------
    f_lambda:
        1-D array of length n+1; f_lambda[j] = f_lambda(t_j) on t_grid.
    R_lambda:
        1-D array of length n+1; resolvent kernel R_lambda(t_j) on t_grid.
        Used for the deterministic part of the stabilized mechanism.
    t_grid:
        1-D array of n+1 uniformly spaced time nodes starting at 0.
    sigma_func:
        Callable sigma(X) applied element-wise to arrays of path values.
    mu_func:
        1-D array of length n+1; legacy parameter, kept for API compatibility
        but **not used** in path generation.  Drift is encoded implicitly
        through ``m0`` and ``R_lambda`` for both mechanisms.
    phi_func:
        1-D array of length n+1.  **Legacy / unused** in path generation.
        Kept for API compatibility.  The deterministic baseline for both
        mechanisms is computed internally as ``m0 + (X0 − m0)*R_lambda[k]``.
    varsigma:
        1-D array of length n+1; stabiliser weights varsigma(t_k).
        Should be all-ones when mechanism='intrinsic'.
    m0:
        Long-run mean (used by the stabilized mechanism).
    X0_samples:
        1-D array of shape (M,) containing initial path values.
    mechanism:
        Either ``'stabilized'`` or ``'intrinsic'``.
    lambda_:
        Scaling parameter of the kernel (appears as 1/lambda_ prefactor).
    batch_size:
        Maximum number of paths simulated simultaneously (memory control).
    seed:
        Seed for the NumPy random Generator; ensures reproducibility.

    Returns
    -------
    dict with keys:
        ``'X'``          – ndarray of shape (n+1, M), all simulated paths.
        ``'mean'``       – ndarray of shape (n+1,), sample mean over M paths.
        ``'variance'``   – ndarray of shape (n+1,), sample variance over M paths.
        ``'sigma2_mean'``– ndarray of shape (n+1,), sample mean of sigma^2(X_t).
    """
    if mechanism not in ('stabilized', 'intrinsic'):
        raise ValueError(f"mechanism must be 'stabilized' or 'intrinsic', got {mechanism!r}")

    n = len(t_grid) - 1
    M_total = len(X0_samples)
    dt = float(t_grid[1] - t_grid[0])  # noqa: F841  (kept for potential future use)

    rng = np.random.default_rng(seed)

    # Pre-allocate storage for all paths
    X_all = np.zeros((n + 1, M_total))

    for batch_start in range(0, M_total, batch_size):
        batch_end = min(batch_start + batch_size, M_total)
        M = batch_end - batch_start
        X0_batch = X0_samples[batch_start:batch_end]          # (M,)

        # Brownian increments: DW[l] ~ N(0, dt), shape (n, M)
        DW = rng.standard_normal((n, M)) * np.sqrt(dt)

        # Path array for this batch
        X = np.zeros((n + 1, M))
        X[0] = X0_batch

        # a[l] = varsigma[l] * sigma(X[l]) * DW[l], accumulated across steps
        a = np.zeros((n, M))
        a[0] = varsigma[0] * sigma_func(X[0]) * DW[0]

        for k in range(1, n + 1):
            # Discrete convolution: sum_{l=0}^{k-1} a[l] * f_lambda[k-l]
            # f_lambda[k:0:-1] = [f_lambda[k], f_lambda[k-1], ..., f_lambda[1]] (k values)
            # a[:k]            has shape (k, M)
            # result           has shape (M,)
            stoch_k = a[:k].T @ f_lambda[k:0:-1]

            # Deterministic baseline — identical for both mechanisms:
            #   X_t = m0 + (X0 − m0)*R_λ(t) + stochastic
            # ⟹ E[X_t] = m0  (stochastic integral has zero mean).
            # The mechanisms differ only in varsigma:
            #   stabilized: varsigma(t) flattens Var(X_t) explicitly.
            #   intrinsic:  varsigma ≡ 1; drift mu(t) achieves flat variance.
            det_k = m0 + (X0_batch - m0) * R_lambda[k]

            X[k] = det_k + stoch_k / lambda_

            # Prepare a[k] for the next iteration (not needed after last step)
            if k < n:
                a[k] = varsigma[k] * sigma_func(X[k]) * DW[k]

        X_all[:, batch_start:batch_end] = X

    # Aggregate statistics across all paths
    X_mean = X_all.mean(axis=1)
    X_var = X_all.var(axis=1)
    sigma2_mean = np.array([
        np.mean(sigma_func(X_all[k]) ** 2) for k in range(n + 1)
    ])

    return {
        'X': X_all,
        'mean': X_mean,
        'variance': X_var,
        'sigma2_mean': sigma2_mean,
    }


def simulate_coupled_paths(
    f_lambda: np.ndarray,
    R_lambda: np.ndarray,
    t_grid: np.ndarray,
    sigma_func: callable,
    varsigma: np.ndarray,
    m0: float,
    X0_values: list,
    lambda_: float,
    M_paths: int = 10000,
    seed: int = 42,
) -> dict:
    """Simulate coupled SVIE paths driven by the same Brownian noise.

    All initial conditions in ``X0_values`` share identical Brownian increments
    DW, so differences between the resulting paths are purely due to different
    starting points (and the resulting sigma(X) evaluations).  This coupling
    allows estimation of pathwise distances such as E[|X_t - X'_t|^2]^{1/2}.

    The stabilized semi-integrated Euler scheme is used for all trajectories:

        X_{t_k} = m0 + (X0 - m0)*R_lambda[k]
                  + (1/lambda_) * sum_{l=0}^{k-1}
                        varsigma[l] * sigma(X_{t_l}) * f_lambda[k-l] * DW_l

    Parameters
    ----------
    f_lambda:
        1-D array of length n+1; kernel values f_lambda(t_j) on t_grid.
    R_lambda:
        1-D array of length n+1; resolvent kernel R_lambda(t_j) on t_grid.
    t_grid:
        1-D array of n+1 uniformly spaced time nodes starting at 0.
    sigma_func:
        Callable sigma(X) applied element-wise to arrays of path values.
    varsigma:
        1-D array of length n+1; stabiliser weights varsigma(t_k).
    m0:
        Long-run mean used in the deterministic part.
    X0_values:
        List of initial conditions.  Each element is either a scalar (all
        M_paths paths start at that value) or a 1-D array of length M_paths.
    lambda_:
        Scaling parameter of the kernel.
    M_paths:
        Number of Monte Carlo paths per initial condition.
    seed:
        Seed for the NumPy random Generator.

    Returns
    -------
    dict with keys:
        ``'X_list'``       – list of ndarrays, each of shape (n+1, M_paths),
                             one per entry in X0_values.
        ``'distance_L2'``  – ndarray of shape (n+1,);
                             E[|X_t - X'_t|^2]^{1/2} between the first two
                             trajectories (zero if fewer than two conditions).
    """
    n = len(t_grid) - 1
    dt = float(t_grid[1] - t_grid[0])
    rng = np.random.default_rng(seed)

    # Single shared Brownian increment array for all initial conditions
    DW = rng.standard_normal((n, M_paths)) * np.sqrt(dt)   # (n, M_paths)

    X_list = []
    for X0_val in X0_values:
        if np.isscalar(X0_val):
            X0_arr = np.full(M_paths, float(X0_val))
        else:
            X0_arr = np.asarray(X0_val, dtype=float)
            if X0_arr.shape != (M_paths,):
                raise ValueError(
                    f"Each element of X0_values must be a scalar or array of length "
                    f"M_paths={M_paths}; got shape {X0_arr.shape}."
                )

        X = np.zeros((n + 1, M_paths))
        X[0] = X0_arr

        a = np.zeros((n, M_paths))
        a[0] = varsigma[0] * sigma_func(X[0]) * DW[0]

        for k in range(1, n + 1):
            # Discrete stochastic convolution (same formula as simulate_paths_transformed)
            stoch_k = a[:k].T @ f_lambda[k:0:-1]   # (M_paths,)

            det_k = m0 + (X0_arr - m0) * R_lambda[k]
            X[k] = det_k + stoch_k / lambda_

            if k < n:
                a[k] = varsigma[k] * sigma_func(X[k]) * DW[k]

        X_list.append(X)

    # L2 distance between first two trajectory sets
    if len(X_list) >= 2:
        diff = X_list[0] - X_list[1]                          # (n+1, M_paths)
        distance_L2 = np.sqrt(np.mean(diff ** 2, axis=1))    # (n+1,)
    else:
        distance_L2 = np.zeros(n + 1)

    return {
        'X_list': X_list,
        'distance_L2': distance_L2,
    }
