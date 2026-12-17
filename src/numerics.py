"""Numerical building blocks shared by the model, the estimators and the design tools."""

import numpy as np

REFINE = 10          # RK4 substeps per state interval (accuracy of the flow map Φ)


def rk4_solve(rhs_fn, y0, times):
    """Classical RK4 on the given time nodes; rhs_fn(t, y) returns dy/dt for the state vector y."""
    ns, nv = len(times), len(y0)
    y = np.zeros((ns, nv))
    y[0] = y0
    for i in range(ns - 1):
        dt = times[i + 1] - times[i]
        t = times[i]
        k1 = np.array(rhs_fn(t, y[i]))
        k2 = np.array(rhs_fn(t + dt / 2, y[i] + dt / 2 * k1))
        k3 = np.array(rhs_fn(t + dt / 2, y[i] + dt / 2 * k2))
        k4 = np.array(rhs_fn(t + dt, y[i] + dt * k3))
        y[i + 1] = y[i] + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


def log_fd(fn, theta, cols, eps):
    """Central FD of fn(θ) w.r.t. ln θ_j for j in cols, stacked as the last axis.

    eps[j] is the relative step for parameter j. Log-parameter sensitivities are used throughout
    because the parameters differ by many orders of magnitude; correlations are invariant to this
    diagonal rescaling, condition numbers are not."""
    out = []
    for j in cols:
        tp, tm = theta.copy(), theta.copy()
        tp[j] *= (1 + eps[j])
        tm[j] *= (1 - eps[j])
        out.append((np.asarray(fn(tp), float) - np.asarray(fn(tm), float)) / (2 * eps[j]))
    if not out:
        return np.zeros(np.shape(fn(theta)) + (0,))
    return np.stack(out, axis=-1)


def safe_inv(X):
    """Inverse, falling back to the pseudo-inverse for a singular matrix."""
    try:
        return np.linalg.inv(X)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(X)


def corr(Cov):
    """Correlation matrix of a covariance matrix (NaN where a variance is zero)."""
    sd = np.sqrt(np.clip(np.diag(Cov), 0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        return Cov / np.outer(sd, sd)


def sandwich_cov(B, M):
    """Σ = B⁻¹ M B⁻¹, symmetrised."""
    Binv = safe_inv(B)
    Sigma = Binv @ M @ Binv
    return 0.5 * (Sigma + Sigma.T)
