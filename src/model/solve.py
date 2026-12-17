"""Integrating the SB model: single trajectories, the one-interval flow map, and batches."""

import numpy as np

from ..numerics import REFINE
from .sb import CLIP, arrhenius, sb_rhs_alpha


def _clamp(par, x, theta):
    return x if par.clamp is None else par.clamp(x, theta)


def trajectory(par, theta, Tk, t_fine, idx, Tref):
    """State trajectory at temperature Tk [K] on the state nodes t_fine[idx]: a batch of one."""
    theta = np.asarray(theta, float)[:, None]
    return batch_states(par, theta, np.array([float(Tk)]), Tref, t_fine, np.asarray(idx))[:, 0]


def flow_map(par, x, theta, Tk, dt_fine, Tref, refine=REFINE):
    """Φ: one state interval (`refine` RK4 substeps), applied elementwise to a vector of states.

    The collocation residual of the tracking estimators is built from Φ (not from a finite-
    difference derivative operator) so that the physics constraint the penalty encodes is *the same
    map* the NLS solver uses. Any mismatch here shows up amplified in the correlations, because SᵀS
    is ill-conditioned (cond ~ 1e6)."""
    x = np.asarray(x, float)
    for _ in range(refine):
        k1 = par.rhs(x, theta, Tk, Tref)
        k2 = par.rhs(x + dt_fine / 2 * k1, theta, Tk, Tref)
        k3 = par.rhs(x + dt_fine / 2 * k2, theta, Tk, Tref)
        k4 = par.rhs(x + dt_fine * k3, theta, Tk, Tref)
        x = _clamp(par, x + dt_fine / 6 * (k1 + 2 * k2 + 2 * k3 + k4), theta)
    return x


def batch_states(par, thetas, Tks, Tref, t_fine, idx):
    """RK4 for a batch of (θ, T) at once — thetas (7, B), Tks (B,) — on the nodes t_fine[idx],
    returned as (len(idx), B). Classical RK4 with a fixed step, the state clamped at completion
    (Parameterisation.clamp) after every step."""
    B = len(Tks)
    x = np.broadcast_to(np.asarray(par.x0(thetas), float), (B,)).copy()
    out = np.empty((len(idx), B))
    out[0] = x
    dt, f, k = t_fine[1] - t_fine[0], par.rhs, 1
    for i in range(1, len(t_fine)):
        k1 = f(x, thetas, Tks, Tref)
        k2 = f(x + dt / 2 * k1, thetas, Tks, Tref)
        k3 = f(x + dt / 2 * k2, thetas, Tks, Tref)
        k4 = f(x + dt * k3, thetas, Tks, Tref)
        x = _clamp(par, x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), thetas)
        if k < len(idx) and i == idx[k]:
            out[k] = x
            k += 1
    return out


def final_states(par, thetas, Tks, Tref, t_end, n_steps):
    """State at t_end of a batch of (θ, T) — thetas (7, B), Tks (B,) — after n_steps RK4 steps:
    batch_states(…)[-1], for many parameter draws at one time (simulated predictions).

    The SB rate in α, k·αᵐ(1−α)ⁿ, has a fast path with the same steps, clip and completion clamp:
    the Arrhenius factor is constant along a trajectory, so it is computed once, and the rate as
    k·exp(m·ln α + n·ln(1−α)) costs one exp where the two powers cost two exps and two logs."""
    if par.rhs is not sb_rhs_alpha:
        t = np.linspace(0.0, float(t_end), int(n_steps) + 1)
        return batch_states(par, thetas, Tks, Tref, t, np.array([0, int(n_steps)]))[-1]
    k = arrhenius(thetas, np.asarray(Tks, float), Tref)
    m, n = thetas[2], thetas[3]
    lo = np.where(m > 0, CLIP, 1e-300)       # α⁰ = 1 for m = 0: no clip, and 0·ln α stays finite
    hi = 1 - CLIP

    def f(a):
        ac = np.clip(a, lo, hi)
        return np.where(a >= 1, 0.0, k * np.exp(m * np.log(ac) + n * np.log1p(-ac)))

    B = np.shape(thetas)[1]
    x = np.broadcast_to(np.asarray(par.x0(thetas), float), (B,)).copy()
    dt = float(t_end) / int(n_steps)
    for _ in range(int(n_steps)):
        k1 = f(x)
        k2 = f(x + dt / 2 * k1)
        k3 = f(x + dt / 2 * k2)
        k4 = f(x + dt * k3)
        x = _clamp(par, x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), thetas)
    return x


def measured_curves(par, theta, temps_C, Tref_C, t):
    """y(t) = a + c·x(t) at each temperature in temps_C, on the uniform time grid t (t[0] = 0);
    k_ref = θ[0] is the rate at Tref_C. Returns (len(temps_C), len(t))."""
    T_K = np.asarray(temps_C, float) + 273.15
    a, c = par.obs(theta)
    thetas = np.repeat(np.asarray(theta, float)[:, None], len(T_K), axis=1)
    x = batch_states(par, thetas, T_K, float(Tref_C) + 273.15, t, np.arange(len(t)))
    return (a + c * x).T
