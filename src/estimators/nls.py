"""NLS on the exact ODE solution: the Fisher information / Cramér–Rao bound.

    H₀(θ) = ½‖z*(θ) − Y‖²,    Σ₀ = σ²(SᵀS)⁻¹,    S = ∂z*/∂ln θ

z* does not depend on the data, so this is a genuine NLS problem. No λ: it is the reference line
the tracking estimators converge to as λ → ∞.
"""

import numpy as np

from ..grid import obs_operators
from ..model.sensitivities import design_sensitivities
from ..model.solve import trajectory


def outputs(par, theta, temps_C, Tref_C, grid, Os):
    """Predicted data z = O_T(a + c·x_T): each per-temperature state trajectory on the state grid,
    mapped through the observation operator, projected to that temperature's observed runs, then
    stacked. k_ref = θ[0] is the rate at Tref_C."""
    T_K = np.asarray(temps_C, float) + 273.15
    t_fine, idx = grid.fine()
    Tref = float(Tref_C) + 273.15
    a, c = par.obs(theta)
    return np.concatenate([O @ (a + c * trajectory(par, theta, Tk, t_fine, idx, Tref))
                           for Tk, O in zip(T_K, Os)])


def fisher_bm(par, theta, temps_C, Tref_C, grid, obs, keys):
    """(B, M) = (SᵀS, SᵀS) with S = ∂z*/∂ln θ_keys, the exact-solution sensitivity of the predicted
    DATA at the observed runs, so the observation operator's own θ-dependence (C0, L0 in the
    α-model) and the IC shift are both included. σ² is factored out. `obs`: see obs_operators.

    S is the observed rows of the batched sensitivities of every state node (one integration for
    all temperatures and perturbations), O_T ∂x/∂ln θ per temperature; the same central differences
    as differentiating outputs() term by term."""
    Os = obs_operators(grid.n_state, obs, len(temps_C))
    S_nodes = design_sensitivities(par, theta, temps_C, Tref_C, grid, keys)
    S = np.concatenate([O @ S_T for O, S_T in zip(Os, S_nodes)])
    return S.T @ S, S.T @ S
