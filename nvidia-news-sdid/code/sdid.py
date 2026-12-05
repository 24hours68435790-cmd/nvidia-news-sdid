"""Synthetic difference-in-differences (Arkhangelsky, Athey, Hirshberg, Imbens & Wager, 2021, AER).

A line-by-line port of the reference R package `synthdid` (github.com/synth-inference/synthdid),
using only numpy, so every step can be read and checked by hand.

Data layout used throughout: Y is an (N x T) matrix, one row per firm, one column per day.
The first N0 rows are control (donor) firms, the last N - N0 rows are treated.
The first T0 columns are pre-treatment days, the last T - T0 columns are post-treatment days.
"""
import numpy as np


# ---------------------------------------------------------------- weight solver (Frank-Wolfe)
def _fw_step(A, x, b, eta):
    """One Frank-Wolfe step for  min ||A x - b||^2 + eta ||x||^2  over the simplex."""
    Ax = A @ x
    half_grad = (Ax - b) @ A + eta * x
    i = int(np.argmin(half_grad))
    d_x = -x.copy()
    d_x[i] = 1 - x[i]
    if np.all(d_x == 0):
        return x
    d_err = A[:, i] - Ax
    step = -(half_grad @ d_x) / (np.sum(d_err ** 2) + eta * np.sum(d_x ** 2))
    return x + min(1.0, max(0.0, step)) * d_x


def _sc_weight_fw(Y, zeta, intercept=True, weights=None, min_decrease=1e-3, max_iter=1000):
    """Find simplex weights w so that Y[:, :-1] @ w tracks the last column Y[:, -1].

    Penalised by zeta^2 * ||w||^2 (ridge), which spreads weight across donors.
    With intercept=True each column is demeaned first, so only the *shape* must match, not the level.
    """
    n_rows, n_cols = Y.shape[0], Y.shape[1] - 1
    w = np.full(n_cols, 1.0 / n_cols) if weights is None else weights.copy()
    if intercept:
        Y = Y - Y.mean(axis=0, keepdims=True)
    A, b = Y[:, :n_cols], Y[:, n_cols]
    eta = n_rows * zeta ** 2
    vals = []
    t = 0
    while t < max_iter and (t < 2 or vals[-2] - vals[-1] > min_decrease ** 2):
        w = _fw_step(A, w, b, eta)
        err = Y @ np.append(w, -1.0)
        vals.append(zeta ** 2 * np.sum(w ** 2) + np.sum(err ** 2) / n_rows)
        t += 1
    return w


def _sparsify(v):
    """Drop weights below a quarter of the largest one, then renormalise (as in the R package)."""
    v = np.where(v <= v.max() / 4, 0.0, v)
    return v / v.sum()


def _collapsed_form(Y, N0, T0):
    """Average the treated rows into one row and the post days into one column."""
    top = np.hstack([Y[:N0, :T0], Y[:N0, T0:].mean(axis=1, keepdims=True)])
    bot = np.hstack([Y[N0:, :T0].mean(axis=0, keepdims=True), [[Y[N0:, T0:].mean()]]])
    return np.vstack([top, bot])


# ---------------------------------------------------------------- the three estimators
def noise_level(Y, N0, T0):
    """Standard deviation of day-to-day changes of the control firms before treatment."""
    return np.std(np.diff(Y[:N0, :T0], axis=1), ddof=1)


def sdid_weights(Y, N0, T0, method="sdid"):
    """Return (omega, lam): donor weights (length N0) and pre-period day weights (length T0)."""
    N1, T1 = Y.shape[0] - N0, Y.shape[1] - T0
    if method == "did":                       # plain difference-in-differences: equal weights
        return np.full(N0, 1 / N0), np.full(T0, 1 / T0)

    sigma = noise_level(Y, N0, T0)
    Yc = _collapsed_form(Y, N0, T0)
    min_dec = 1e-5 * sigma

    if method == "sc":                        # synthetic control: no intercept, no ridge, no time weights
        zeta_omega, omega_intercept = 1e-6 * sigma, False
        lam = np.zeros(T0)
    else:                                     # synthetic DiD: ridge zeta = (N1*T1)^(1/4) * sigma
        zeta_omega, omega_intercept = (N1 * T1) ** 0.25 * sigma, True
        zeta_lambda = 1e-6 * sigma
        lam = _sc_weight_fw(Yc[:N0, :], zeta_lambda, True, None, min_dec, 100)
        lam = _sc_weight_fw(Yc[:N0, :], zeta_lambda, True, _sparsify(lam), min_dec, 10000)

    omega = _sc_weight_fw(Yc[:, :T0].T, zeta_omega, omega_intercept, None, min_dec, 100)
    omega = _sc_weight_fw(Yc[:, :T0].T, zeta_omega, omega_intercept, _sparsify(omega), min_dec, 10000)
    return omega, lam


def estimate(Y, N0, T0, method="sdid", return_weights=False):
    """Average treatment effect on the treated over all post days.

    tau = [treated post - weighted treated pre] - [synthetic post - weighted synthetic pre]
    """
    N1, T1 = Y.shape[0] - N0, Y.shape[1] - T0
    omega, lam = sdid_weights(Y, N0, T0, method)
    row_w = np.concatenate([-omega, np.full(N1, 1 / N1)])
    col_w = np.concatenate([-lam, np.full(T1, 1 / T1)])
    tau = row_w @ Y @ col_w
    return (tau, omega, lam) if return_weights else tau


def effect_path(Y, N0, T0, omega, lam):
    """Day-by-day effect: gap(t) - weighted pre-period gap, where gap = treated - synthetic control.

    Averaging the post-period entries of this path gives exactly the estimate() number.
    """
    gap = Y[N0:].mean(axis=0) - omega @ Y[:N0]
    return gap - lam @ gap[:T0]


def placebo_se(Y, N0, T0, method="sdid"):
    """Placebo standard error (Algorithm 4 of the paper), for a single treated unit.

    Each control firm in turn is pretended to be treated, the remaining controls are its donors,
    and the estimator is re-run. The spread of these fake effects is the standard error.
    Returns (se, placebo_estimates).
    """
    controls = Y[:N0]
    ests = []
    for j in range(N0):
        Yp = np.vstack([np.delete(controls, j, axis=0), controls[j:j + 1]])
        ests.append(estimate(Yp, N0 - 1, T0, method))
    ests = np.array(ests)
    r = len(ests)
    return np.sqrt((r - 1) / r) * np.std(ests, ddof=1), ests
