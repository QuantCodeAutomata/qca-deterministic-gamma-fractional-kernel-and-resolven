"""
Deterministic kernel functions for stochastic Volterra integral equations
with gamma/fractional kernels.

Provides kernel evaluation, Laplace-inversion–based resolvent computation,
convolution, and diagnostic utilities.
"""

import numpy as np
import scipy.special
import scipy.integrate
import mpmath

# ---------------------------------------------------------------------------
# Module-level cache for f_gamma_laplace_inversion results
# ---------------------------------------------------------------------------
_f_cache: dict = {}


# ---------------------------------------------------------------------------
# 1. Gamma kernel
# ---------------------------------------------------------------------------

def kernel_gamma(alpha: float, rho: float, t: np.ndarray) -> np.ndarray:
    """Evaluate the gamma kernel K_{alpha,rho}(t).

    .. math::
        K_{\\alpha,\\rho}(t) = \\frac{e^{-\\rho t}\\, t^{\\alpha-1}}{\\Gamma(\\alpha)},
        \\quad t > 0.

    At ``t = 0`` the kernel has a singularity when ``alpha < 1``; it is set to
    ``0.0`` there to allow downstream numerical routines (e.g. trapezoidal
    convolution) to handle the endpoint gracefully.

    Parameters
    ----------
    alpha : float
        Shape parameter; must satisfy ``alpha > 0``.
    rho : float
        Exponential damping rate; ``rho >= 0``.
    t : np.ndarray
        Time points at which to evaluate the kernel (any shape).

    Returns
    -------
    np.ndarray
        Kernel values, same shape as ``t``, dtype float64.
        ``K[i] = 0.0`` whenever ``t[i] <= 0``.

    Examples
    --------
    >>> import numpy as np
    >>> K = kernel_gamma(0.9, 0.0, np.array([0.0, 1.0, 2.0]))
    >>> K[0]  # singularity handled
    0.0
    """
    t = np.asarray(t, dtype=np.float64)
    result = np.zeros_like(t, dtype=np.float64)
    mask = t > 0.0
    result[mask] = (
        np.exp(-rho * t[mask])
        * t[mask] ** (alpha - 1.0)
        / scipy.special.gamma(alpha)
    )
    return result


# ---------------------------------------------------------------------------
# 2. Resolvent density via numerical Laplace inversion
# ---------------------------------------------------------------------------

def f_gamma_laplace_inversion(
    alpha: float,
    rho: float,
    lambda_: float,
    t_grid: np.ndarray,
) -> np.ndarray:
    """Compute the resolvent density f_{alpha,rho,lambda} by Laplace inversion.

    The resolvent density has Laplace transform

    .. math::
        \\mathcal{L}_f(s)
        = \\frac{\\lambda}{\\lambda + (s + \\rho)^\\alpha},

    and is inverted numerically using :func:`mpmath.invertlaplace` with
    Talbot's method at ``mp.dps = 25`` decimal places.

    Results are **cached** by ``(alpha, rho, lambda_)`` together with the
    grid specification ``(n, t_min, t_max)``; subsequent calls with the same
    arguments return the cached array immediately.

    Parameters
    ----------
    alpha : float
        Kernel shape parameter; ``0 < alpha <= 1``.
    rho : float
        Exponential damping rate; ``rho >= 0``.
    lambda_ : float
        Intensity parameter; ``lambda_ > 0``.
    t_grid : np.ndarray
        1-D array of time points, with ``t_grid[0] >= 0``.

    Returns
    -------
    np.ndarray
        Float64 array of length ``len(t_grid)``.
        ``f[0] = 0.0`` when ``t_grid[0] == 0`` (singularity / initial value).

    Notes
    -----
    The Talbot method is generally faster and more accurate than de Hoog for
    smooth Laplace transforms on moderate time intervals.
    """
    t_grid = np.asarray(t_grid, dtype=np.float64)
    n = len(t_grid)

    cache_key = (
        alpha, rho, lambda_,
        n,
        float(t_grid[0]) if n > 0 else 0.0,
        float(t_grid[-1]) if n > 0 else 0.0,
    )
    if cache_key in _f_cache:
        return _f_cache[cache_key]

    _alpha = mpmath.mpf(alpha)
    _rho = mpmath.mpf(rho)
    _lam = mpmath.mpf(lambda_)

    def L_f(s: mpmath.mpf) -> mpmath.mpf:
        return _lam / (_lam + (s + _rho) ** _alpha)

    result = np.zeros(n, dtype=np.float64)

    old_dps = mpmath.mp.dps
    try:
        mpmath.mp.dps = 25
        for i in range(n):
            if t_grid[i] == 0.0:
                result[i] = 0.0
            else:
                val = mpmath.invertlaplace(
                    L_f, mpmath.mpf(str(t_grid[i])), method="talbot"
                )
                result[i] = float(val)
    finally:
        mpmath.mp.dps = old_dps

    _f_cache[cache_key] = result
    return result


# ---------------------------------------------------------------------------
# 3. Survival function R_lambda(t) = 1 - integral_0^t f(u) du
# ---------------------------------------------------------------------------

def R_from_f(f: np.ndarray, t_grid: np.ndarray) -> np.ndarray:
    """Compute the resolvent survival function R_lambda(t).

    .. math::
        R_\\lambda(t) = 1 - \\int_0^t f(u)\\, du.

    The integral is approximated by :func:`scipy.integrate.cumulative_trapezoid`
    with ``initial=0``, so ``R[0] = 1.0`` exactly.

    Parameters
    ----------
    f : np.ndarray
        Resolvent density evaluated on ``t_grid``.
    t_grid : np.ndarray
        1-D array of monotone time points, same length as ``f``.

    Returns
    -------
    np.ndarray
        Float64 array of the same length as ``t_grid``.
        ``R[0] = 1.0``; should decrease monotonically toward its asymptotic
        level for well-posed parameters.
    """
    f = np.asarray(f, dtype=np.float64)
    t_grid = np.asarray(t_grid, dtype=np.float64)
    cumint = scipy.integrate.cumulative_trapezoid(f, t_grid, initial=0.0)
    return (1.0 - cumint).astype(np.float64)


# ---------------------------------------------------------------------------
# 4. Discrete trapezoidal convolution (K * f)(t_k)
# ---------------------------------------------------------------------------

def convolution_K_f(
    K: np.ndarray,
    f: np.ndarray,
    t_grid: np.ndarray,
) -> np.ndarray:
    """Compute the trapezoidal convolution (K * f)(t_k).

    .. math::
        (K * f)(t_k) = \\int_0^{t_k} K(t_k - s)\\, f(s)\\, ds,
        \\quad k = 0, 1, \\dots, n-1.

    The integral is discretised with the trapezoidal rule on the supplied
    grid.  When ``alpha < 1`` the kernel is singular at the origin
    (``K(0) = +infinity``); this is handled by the convention adopted in
    :func:`kernel_gamma` of returning ``K[0] = 0.0``.  Consequently the
    trapezoidal weight at the singular endpoint ``s = t_k`` is multiplied by
    zero, which is equivalent to integrating over interior points only.

    Parameters
    ----------
    K : np.ndarray
        Kernel values on ``t_grid``; ``K[0]`` should be ``0.0`` (singularity
        handled).
    f : np.ndarray
        Resolvent density on ``t_grid``, same length as ``K``.
    t_grid : np.ndarray
        1-D monotone time grid, same length as ``K`` and ``f``.

    Returns
    -------
    np.ndarray
        Float64 array of length ``len(t_grid)``.
        ``conv[0] = 0.0`` by definition (empty integral).

    Notes
    -----
    The inner loop runs in O(n^2) time.  For large grids a fast-Fourier
    convolution should be considered, but is not implemented here to keep
    the dependency list minimal.
    """
    K = np.asarray(K, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    t_grid = np.asarray(t_grid, dtype=np.float64)
    n = len(t_grid)
    result = np.zeros(n, dtype=np.float64)

    for k in range(1, n):
        # K[k-j] for j = 0,...,k; K[0] = 0 zeros the singular endpoint j = k.
        k_vals = K[k::-1]          # shape (k+1,): K[k], K[k-1], ..., K[0]
        integrand = k_vals * f[: k + 1]
        result[k] = np.trapz(integrand, t_grid[: k + 1])

    return result


# ---------------------------------------------------------------------------
# 5. Asymptotic level
# ---------------------------------------------------------------------------

def asymptotic_level(alpha: float, rho: float, lambda_: float) -> float:
    """Return the long-time asymptotic level of R_lambda(t).

    .. math::
        a =
        \\begin{cases}
            \\dfrac{1}{1 + \\lambda\\, \\rho^{-\\alpha}} & \\rho > 0, \\\\
            0 & \\rho = 0.
        \\end{cases}

    For the purely fractional case ``rho = 0`` the resolvent density is not
    integrable over ``[0, infinity)``, so ``R_lambda(t) -> 0`` as ``t -> inf``.

    Parameters
    ----------
    alpha : float
        Kernel shape parameter.
    rho : float
        Exponential damping rate.
    lambda_ : float
        Intensity parameter.

    Returns
    -------
    float
        Asymptotic level ``a`` in ``[0, 1)``.
    """
    if rho == 0.0:
        return 0.0
    return 1.0 / (1.0 + lambda_ * rho ** (-alpha))


# ---------------------------------------------------------------------------
# 6. Resolvent identity residual
# ---------------------------------------------------------------------------

def validate_resolvent_identity(
    K: np.ndarray,
    f: np.ndarray,
    t_grid: np.ndarray,
    lambda_: float,
) -> np.ndarray:
    """Check the resolvent identity f + lambda * (K * f) = lambda * K.

    The resolvent density ``f`` satisfies the Volterra equation

    .. math::
        f(t) + \\lambda \\int_0^t K(t - s)\\, f(s)\\, ds = \\lambda\\, K(t).

    This function returns the pointwise residual so that its magnitude
    reflects the combined numerical error from the Laplace inversion and
    the trapezoidal convolution.

    Parameters
    ----------
    K : np.ndarray
        Kernel values on ``t_grid``.
    f : np.ndarray
        Resolvent density on ``t_grid``.
    t_grid : np.ndarray
        1-D monotone time grid.
    lambda_ : float
        Intensity parameter.

    Returns
    -------
    np.ndarray
        Residual array ``f + lambda_ * conv(K, f) - lambda_ * K``.
        Ideally close to zero everywhere.
    """
    conv = convolution_K_f(K, f, t_grid)
    return f + lambda_ * conv - lambda_ * K


# ---------------------------------------------------------------------------
# 7. Monotonicity diagnostic
# ---------------------------------------------------------------------------

def monotonicity_violations(R: np.ndarray) -> int:
    """Count indices where R increases (violations of monotone decrease).

    Parameters
    ----------
    R : np.ndarray
        Survival function values, expected to be non-increasing.

    Returns
    -------
    int
        Number of indices ``i`` such that ``R[i + 1] > R[i]``.
        Zero indicates a perfectly monotone decreasing sequence.
    """
    R = np.asarray(R, dtype=np.float64)
    return int(np.sum(R[1:] > R[:-1]))


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import time

    alpha, rho, lambda_ = 0.9, 0.0, 0.2
    T, n = 10.0, 2000

    print(
        f"Self-test: alpha={alpha}, rho={rho}, lambda_={lambda_}, T={T}, n={n}"
    )
    t_grid = np.linspace(0.0, T, n)

    # --- kernel ---
    t0 = time.perf_counter()
    K = kernel_gamma(alpha, rho, t_grid)
    print(f"  kernel_gamma:     K[1]={K[1]:.6f}  ({time.perf_counter()-t0:.3f}s)")

    # --- resolvent density ---
    t0 = time.perf_counter()
    f = f_gamma_laplace_inversion(alpha, rho, lambda_, t_grid)
    elapsed = time.perf_counter() - t0
    print(
        f"  f_laplace_inv:    f[200]={f[200]:.6f},  f[1000]={f[1000]:.6f}"
        f"  ({elapsed:.1f}s)"
    )

    # --- survival function ---
    R = R_from_f(f, t_grid)
    print(
        f"  R_from_f:         R[0]={R[0]:.6f},  R[-1]={R[-1]:.6f}"
    )

    # --- asymptotic level ---
    a = asymptotic_level(alpha, rho, lambda_)
    print(f"  asymptotic_level: a={a:.6f}  (rho=0 => 0.0)")

    # --- monotonicity ---
    viol = monotonicity_violations(R)
    print(f"  monotonicity_violations: {viol}")

    # --- convolution ---
    t0 = time.perf_counter()
    conv = convolution_K_f(K, f, t_grid)
    print(
        f"  convolution_K_f:  conv[200]={conv[200]:.6f},  conv[1000]={conv[1000]:.6f}"
        f"  ({time.perf_counter()-t0:.3f}s)"
    )

    # --- resolvent identity residual ---
    residual = validate_resolvent_identity(K, f, t_grid, lambda_)
    max_res = float(np.max(np.abs(residual[1:])))  # skip index 0
    print(f"  resolvent residual: max|residual[1:]| = {max_res:.3e}")

    print("Self-test complete.")
