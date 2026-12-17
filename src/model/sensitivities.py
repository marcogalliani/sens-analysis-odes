"""Sensitivities of the measured quantity, s = ∂y(T, t)/∂ln θ.

The NLS information is additive over runs, M = Σ s sᵀ, so the sensitivity of every (temperature,
state node) is computed once, in one batched integration, and any design is scored by summing outer
products of its rows: the NLS estimator (estimators.nls) and the design tools (design) both build
their information this way. Central differences, with the parameterisation's own steps.

The local sensitivity analysis (src.sensitivity) uses the same differences along whole trajectories
(trajectory_sensitivities).
"""

import numpy as np

from .solve import batch_states


def _perturbed(par, theta, keys):
    theta = np.asarray(theta, float)
    cols = [par.pkeys.index(k) for k in keys]
    eps = par.fd_eps(theta, par.x0(theta))
    P = len(cols)
    thetas = np.repeat(theta[:, None], 2 * P, axis=1).reshape(len(theta), P, 2)
    for p, j in enumerate(cols):
        thetas[j, p, 0] *= 1 + eps[j]
        thetas[j, p, 1] *= 1 - eps[j]
    return thetas.reshape(len(theta), -1), eps[cols]


def design_sensitivities(par, theta, temps_C, Tref_C, grid, keys):
    """S[T, i, :] = ∂y(T, t_i)/∂ln θ_keys for every temperature and every state node, with
    k_ref = θ[0] the rate at Tref_C. One batched integration for all temperatures and
    perturbations. Returns an array (len(temps_C), n_state, len(keys))."""
    pert, steps = _perturbed(par, theta, keys)
    T_K = np.asarray(temps_C, float) + 273.15
    t_fine, idx = grid.fine()
    nT, P = len(T_K), len(keys)
    thetas = np.repeat(pert[:, None, :], nT, axis=1).reshape(len(theta), -1)   # (7, nT·2P)
    Tks = np.repeat(T_K, 2 * P)
    x = batch_states(par, thetas, Tks, float(Tref_C) + 273.15, t_fine, idx)
    a, c = par.obs(thetas)
    y = (a + c * x).reshape(grid.n_state, nT, P, 2)
    S = (y[..., 0] - y[..., 1]) / (2 * steps)
    return np.transpose(S, (1, 0, 2))


def prediction_sensitivity(par, theta, t_pred, T_pred_C, Tref_C, keys, n_steps=2000):
    """(y, g): the predicted measured value at (t_pred, T_pred) and its gradient ∂y/∂ln θ_keys, the
    ingredients of the c-criterion Var ŷ = σ² gᵀM⁻¹g. t_pred may lie beyond the study horizon (a
    shelf-life prediction at the storage condition)."""
    theta = np.asarray(theta, float)
    pert, steps = _perturbed(par, theta, keys)
    thetas = np.concatenate([theta[:, None], pert], axis=1)
    t = np.linspace(0.0, max(float(t_pred), 0.0), n_steps + 1)
    Tk = np.full(thetas.shape[1], float(T_pred_C) + 273.15)
    x = batch_states(par, thetas, Tk, float(Tref_C) + 273.15, t, np.array([0, n_steps]))[-1]
    a, c = par.obs(thetas)
    y = a + c * x
    g = (y[1::2] - y[2::2]) / (2 * steps)
    return float(y[0]), g


def trajectory_sensitivities(par, theta, temps_C, Tref_C, t, keys, output="y", substeps=1):
    """(v, S): an output along the whole trajectory of every temperature, and its sensitivities
    S[T, i, :] = ∂v(T, t_i)/∂ln θ_keys, on the uniform time grid t (t[0] = 0).

    output "y" is the measured quantity y = a + c·x, "x" the state itself (α in the α-model, where
    C0 and L0 have no effect). k_ref = θ[0] is the rate at Tref_C. One batched integration of the
    nominal and the 2·len(keys) perturbed trajectories of every temperature, with the same steps as
    design_sensitivities, taking `substeps` RK4 steps between consecutive nodes of t (so a long
    window is integrated as finely as a short one). Returns arrays (nT, len(t)) and
    (nT, len(t), len(keys))."""
    theta = np.asarray(theta, float)
    t = np.asarray(t, float)
    substeps = max(1, int(substeps))
    t_fine = np.linspace(t[0], t[-1], (len(t) - 1) * substeps + 1)
    pert, steps = _perturbed(par, theta, keys)
    thetas = np.concatenate([theta[:, None], pert], axis=1)                   # (7, 1 + 2P)
    nb, P = thetas.shape[1], len(keys)
    T_K = np.asarray(temps_C, float) + 273.15
    nT = len(T_K)
    thetas = np.repeat(thetas[:, None, :], nT, axis=1).reshape(len(theta), -1)   # T-major
    x = batch_states(par, thetas, np.repeat(T_K, nb), float(Tref_C) + 273.15, t_fine,
                     np.arange(len(t)) * substeps)
    if output == "y":
        a, c = par.obs(thetas)
        x = a + c * x
    elif output != "x":
        raise ValueError(f"unknown output {output!r}")
    v = x.reshape(len(t), nT, nb)
    vp = v[..., 1:].reshape(len(t), nT, P, 2)
    S = (vp[..., 0] - vp[..., 1]) / (2 * steps)
    return v[..., 0].T, np.transpose(S, (1, 0, 2))
