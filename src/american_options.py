"""
American put pricing on Black–Scholes–Merton (GBM) dynamics.

Finite differences: implicit Euler on the backward PDE in (S, tau), with
American constraint via projection onto immediate exercise.

LSM: Longstaff–Schwartz regression on simulated paths with polynomial basis.
"""

from __future__ import annotations

import numpy as np


def payoff_put(S: np.ndarray | float, K: float) -> np.ndarray | float:
    """Put payoff max(K - S, 0)."""
    return np.maximum(K - np.asarray(S), 0.0)


def solve_tridiag(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray
) -> np.ndarray:
    """
    Solve a tridiagonal system with the Thomas algorithm.

    Parameters
    ----------
    a : (n-1,) subdiagonal
    b : (n,) main diagonal
    c : (n-1,) superdiagonal
    d : (n,) right-hand side
    """
    n = len(b)
    ac = a.astype(float).copy()
    bc = b.astype(float).copy()
    cc = c.astype(float).copy()
    dc = d.astype(float).copy()

    for i in range(1, n):
        m = ac[i - 1] / bc[i - 1]
        bc[i] -= m * cc[i - 1]
        dc[i] -= m * dc[i - 1]

    x = np.empty(n, dtype=float)
    x[-1] = dc[-1] / bc[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (dc[i] - cc[i] * x[i + 1]) / bc[i]
    return x


def american_put_finite_difference(
    K: float = 100.0,
    r: float = 0.03,
    sigma: float = 0.10,
    T: float = 10.0,
    Smax_mult: float = 1.5,
    M: int = 600,
    N: int = 1200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Implicit Euler finite-difference scheme in time-to-maturity tau.

    Evolves the European and American put values on a uniform S-grid.
    The American value applies the constraint V >= intrinsic after each step.

    Returns
    -------
    tau, S, V_european, V_american, intrinsic
    """
    Smax = Smax_mult * K
    dS = Smax / M
    dtau = T / N

    S = np.linspace(0.0, Smax, M + 1)
    tau = np.linspace(0.0, T, N + 1)
    intrinsic = payoff_put(S, K)

    V_eur = np.zeros((N + 1, M + 1))
    V_am = np.zeros((N + 1, M + 1))
    V_eur[0, :] = intrinsic
    V_am[0, :] = intrinsic

    i_idx = np.arange(1, M)
    Si = i_idx * dS
    alpha = 0.5 * sigma**2 * Si**2
    beta = r * Si

    A_i = alpha / dS**2 - beta / (2 * dS)
    B_i = -2 * alpha / dS**2 - r
    C_i = alpha / dS**2 + beta / (2 * dS)

    diag = 1.0 - dtau * B_i
    sub = -dtau * A_i[1:]
    sup = -dtau * C_i[:-1]

    for n in range(N):
        tau_next = tau[n + 1]
        V0_eur = K * np.exp(-r * tau_next)
        V0_am = K
        VM_eur = 0.0
        VM_am = 0.0

        rhs_eur = V_eur[n, 1:M].copy()
        rhs_eur[0] -= (-dtau * A_i[0]) * V0_eur
        rhs_eur[-1] -= (-dtau * C_i[-1]) * VM_eur
        V_int_eur = solve_tridiag(sub, diag, sup, rhs_eur)
        V_eur[n + 1, 0] = V0_eur
        V_eur[n + 1, 1:M] = V_int_eur
        V_eur[n + 1, M] = VM_eur

        rhs_am = V_am[n, 1:M].copy()
        rhs_am[0] -= (-dtau * A_i[0]) * V0_am
        rhs_am[-1] -= (-dtau * C_i[-1]) * VM_am
        V_int_am = solve_tridiag(sub, diag, sup, rhs_am)

        V_am[n + 1, 0] = V0_am
        V_am[n + 1, 1:M] = np.maximum(V_int_am, intrinsic[1:M])
        V_am[n + 1, M] = VM_am
        V_am[n + 1, :] = np.maximum(V_am[n + 1, :], intrinsic)

    return tau, S, V_eur, V_am, intrinsic


def extract_fd_exercise_boundary(
    tau: np.ndarray,
    S: np.ndarray,
    V_am: np.ndarray,
    intrinsic: np.ndarray,
    tol: float = 1e-3,
    intrinsic_eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Approximate exercise boundary S*(tau) from the FD American surface.

    Uses the largest in-the-money grid point where continuation is within
    `tol` of intrinsic, so deep OTM nodes (V ~ 0, payoff ~ 0) are excluded.
    """
    itm = intrinsic > intrinsic_eps
    exercise = (V_am - intrinsic[None, :]) <= tol

    Sstar = np.full(len(tau), np.nan)
    for k in range(len(tau)):
        idx = np.where(exercise[k] & itm)[0]
        if len(idx) > 0:
            Sstar[k] = S[idx.max()]
    return tau, Sstar


def simulate_gbm_paths(
    S0: float,
    r: float,
    sigma: float,
    T: float,
    n_steps: int,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate independent GBM paths under risk-neutral drift; shape (n_paths, n_steps + 1), column 0 is S0."""
    dt = T / n_steps
    Z = rng.standard_normal((n_paths, n_steps))
    increments = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    logS = np.log(S0) + np.cumsum(increments, axis=1)
    S = np.exp(logS)
    return np.column_stack([np.full(n_paths, S0), S])


def poly_basis(x: np.ndarray, degree: int = 2) -> np.ndarray:
    """Polynomial basis columns [1, x, x^2, ...] up to `degree`."""
    x = np.asarray(x)
    return np.vstack([x**d for d in range(degree + 1)]).T


def lsm_american_put(
    S_paths: np.ndarray,
    K: float,
    r: float,
    dt: float,
    basis_degree: int = 2,
) -> tuple[float, np.ndarray, np.ndarray, list[np.ndarray | None]]:
    """
    Longstaff–Schwartz Monte Carlo for an American put; stores regression coefficients.

    Returns
    -------
    price : mean discounted cashflow at t=0
    ex_idx : first exercise time index per path
    stop : (M, N+1) indicator, 1 at exercise time
    coef_list : regression coefficients at each step (or None if skipped)
    """
    M, Np1 = S_paths.shape
    N = Np1 - 1
    disc = np.exp(-r * dt)
    pay = payoff_put(S_paths, K)

    cf = pay[:, N].copy()
    ex_idx = np.full(M, N, dtype=int)
    coef_list: list[np.ndarray | None] = [None] * (N + 1)

    for n in range(N - 1, 0, -1):
        cf = cf * disc
        alive = ex_idx > n
        itm = alive & (pay[:, n] > 0)

        if np.any(itm):
            X = S_paths[itm, n]
            Y = cf[itm]
            B = poly_basis(X, basis_degree)
            coef, *_ = np.linalg.lstsq(B, Y, rcond=None)
            coef_list[n] = coef
            cont = B @ coef
            exercise_now = pay[itm, n] >= cont
            idx_itm = np.where(itm)[0]
            ex_paths = idx_itm[exercise_now]
            cf[ex_paths] = pay[ex_paths, n]
            ex_idx[ex_paths] = n

    cf = cf * disc
    price = float(np.mean(cf))

    stop = np.zeros((M, Np1), dtype=int)
    stop[np.arange(M), ex_idx] = 1

    return price, ex_idx, stop, coef_list


def lsm_american_put_price_only(
    S_paths: np.ndarray,
    K: float,
    r: float,
    dt: float,
    basis_degree: int = 2,
) -> float:
    """LSM price without policy or coefficient output."""
    price, _, _, _ = lsm_american_put(S_paths, K, r, dt, basis_degree=basis_degree)
    return price


def mask_path_after_exercise(stop_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    For visualization: after the first exercise indicator in each row, set NaN.
    """
    A = stop_matrix.astype(float).copy()
    M, Tn = A.shape
    has_one = A.sum(axis=1) > 0
    first = np.where(has_one, A.argmax(axis=1), Tn)
    j = np.arange(Tn)[None, :]
    mask_after = j > first[:, None]
    A[mask_after] = np.nan
    return A, first


def lsm_regression_exercise_boundary(
    coef_list: list[np.ndarray | None],
    K: float,
    T: float,
    dt: float,
    S_min: float = 1e-6,
    n_grid: int = 20001,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract the exercise boundary implied by the fitted LSM regression rule.

    Parameters
    ----------
    coef_list : list of ndarray or None
        Continuation-value polynomial coefficients at each exercise time index,
        in increasing power order. Dates with no fitted regression are skipped.
    K : float
        Put strike.
    T : float
        Time to maturity at inception.
    dt : float
        Time between exercise dates.
    S_min : float, optional
        Lower endpoint of the spot grid.
    n_grid : int, optional
        Number of evenly spaced grid points from ``S_min`` to ``K``.

    Returns
    -------
    tau : ndarray
        Remaining maturities ``T - n * dt``, sorted in ascending order.
    Sstar : ndarray
        Largest in-the-money grid spot satisfying intrinsic value greater than
        or equal to fitted continuation. Dates with no such spot are omitted.

    Notes
    -----
    This is a grid approximation of the fitted LSM exercise-rule boundary
    (intrinsic = continuation), not a statistical summary of exercised spots.
    The strike endpoint is excluded because the exercise rule requires ``S < K``.
    """
    grid = np.linspace(S_min, K, n_grid)
    tau_vals: list[float] = []
    Sstar_vals: list[float] = []

    for n, coef in enumerate(coef_list):
        if coef is None:
            continue
        cont = poly_basis(grid, len(coef) - 1) @ coef
        exercise = (grid < K) & ((K - grid) >= cont)
        if not np.any(exercise):
            continue
        tau_vals.append(T - n * dt)
        Sstar_vals.append(float(np.max(grid[exercise])))

    tau_arr = np.array(tau_vals)
    Sstar_arr = np.array(Sstar_vals)
    order = np.argsort(tau_arr)
    return tau_arr[order], Sstar_arr[order]


def lsm_implied_exercise_boundary(
    S_paths: np.ndarray,
    stop: np.ndarray,
    dt: float,
    T: float,
    quantile: float = 0.80,
    min_exercises: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Implied boundary from LSM exercise decisions.

    Uses a high quantile of exercised spot levels at each time to reduce
    sensitivity to regression noise and outliers versus a simple max.
    """
    _, Np1 = stop.shape
    N = Np1 - 1
    tau_vals: list[float] = []
    Sstar_vals: list[float] = []

    for n in range(1, N):
        ex_idx = np.where(stop[:, n] == 1)[0]
        if len(ex_idx) < min_exercises:
            continue
        S_ex = S_paths[ex_idx, n]
        Sstar_n = float(np.quantile(S_ex, quantile))
        tau_n = T - n * dt
        tau_vals.append(tau_n)
        Sstar_vals.append(Sstar_n)

    tau_arr = np.array(tau_vals)
    Sstar_arr = np.array(Sstar_vals)
    order = np.argsort(tau_arr)
    return tau_arr[order], Sstar_arr[order]


def rolling_median(y: np.ndarray, window: int = 5) -> np.ndarray:
    """Centered rolling median with NumPy only (no pandas)."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    half = window // 2
    out = np.empty(n, dtype=float)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out[i] = np.median(y[lo:hi])
    return out
