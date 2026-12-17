"""Cached computations behind the sections: thin st.cache_data wrappers around the core library.

Arguments are hashable primitives (see Context.model_args / grid_args), so results are reused
across reruns: an edit only recomputes what depends on the design.
"""

import numpy as np
import streamlit as st

from ..design import (InfoModel, PredictionDraws, design_information, design_metrics,
                      design_sensitivities, from_runs, optimal_design, prediction_sensitivity,
                      to_runs)
from ..estimators import correlation_matrices
from ..grid import TimeGrid
from ..model import get_par, measured_curves, theta_from_knobs, trajectory_sensitivities


@st.cache_data(show_spinner=False)
def curves(par_key, ic_mode, knobs, T_star, temps, t_end, n_points=801):
    """(t, y): y(t) per temperature on [0, t_end], k_ref = knobs[-1] at T*."""
    t = np.linspace(0.0, float(t_end), n_points)
    return t, measured_curves(get_par(par_key, ic_mode), theta_from_knobs(*knobs), temps, T_star, t)


@st.cache_data(show_spinner=False)
def extended_curves(par_key, ic_mode, knobs, T_star, temps, t_h, t_end, n_study=241, n_all=481):
    """(t, y): y(t) per temperature on the study window [0, t_h] (n_study points, t_h exact)
    followed, when t_end > t_h, by its extension to t_end (the points of an n_all grid on
    [0, t_end] beyond t_h)."""
    par, theta = get_par(par_key, ic_mode), theta_from_knobs(*knobs)
    t = np.linspace(0.0, float(t_h), n_study)
    y = measured_curves(par, theta, temps, T_star, t)
    if t_end > t_h:
        t2 = np.linspace(0.0, float(t_end), n_all)
        y2 = measured_curves(par, theta, temps, T_star, t2)
        beyond = t2 > t_h
        t, y = np.r_[t, t2[beyond]], np.hstack([y, y2[:, beyond]])
    return t, y


@st.cache_data(show_spinner=False)
def editor_curves(par_key, ic_mode, knobs, T_star, temps, t_h, n_state, refine):
    """(t_fine, y on t_fine, y on the state nodes) per temperature: the trajectories the
    estimators use, on the refined integration grid."""
    grid = TimeGrid(t_h, n_state, refine)
    t_fine, idx = grid.fine()
    y = measured_curves(get_par(par_key, ic_mode), theta_from_knobs(*knobs), temps, T_star, t_fine)
    return t_fine, y, y[:, idx]


@st.cache_data(show_spinner=False)
def sensitivities(par_key, ic_mode, knobs, T_star, temps, t_h, n_state, refine, keys):
    return design_sensitivities(get_par(par_key, ic_mode), theta_from_knobs(*knobs), temps,
                                T_star, TimeGrid(t_h, n_state, refine), list(keys))


@st.cache_data(show_spinner=False)
def prediction(par_key, ic_mode, knobs, T_star, t_pred, T_pred, keys):
    return prediction_sensitivity(get_par(par_key, ic_mode), theta_from_knobs(*knobs), t_pred,
                                  T_pred, T_star, list(keys))


@st.cache_data(show_spinner=False)
def trajectory_sens(par_key, ic_mode, knobs, T_star, temps, t_end, keys, output, n_points=801,
                    substeps=1):
    """(t, v, S): output v ("y" or the state "x") per temperature on n_points over [0, t_end]
    and its sensitivities ∂v/∂ln θ_keys, k_ref = knobs[-1] at T* (re-expressed by the caller);
    `substeps` RK4 steps between output points."""
    t = np.linspace(0.0, float(t_end), n_points)
    v, S = trajectory_sensitivities(get_par(par_key, ic_mode), theta_from_knobs(*knobs), temps,
                                    T_star, t, list(keys), output, substeps)
    return t, v, S


@st.cache_data(show_spinner=False)
def correlations(par_key, ic_mode, knobs_c, Tbar, temps, obs, t_h, n_state, refine, lam, keys,
                 free, rate_mode, alpha_r):
    """estimators.correlation_matrices; knobs_c has k_ref re-centred at T̄."""
    return correlation_matrices(get_par(par_key, ic_mode), theta_from_knobs(*knobs_c), temps,
                                Tbar, TimeGrid(t_h, n_state, refine), obs, lam, keys, free,
                                rate_mode, alpha_r)


@st.cache_data(show_spinner=False)
def optimal(par_key, ic_mode, knobs, T_star, t_h, n_state, refine, keys, free, mode, ref,
            cand_temps, cand_nodes, crit, budget, max_temps, max_rep, t_pred, T_pred):
    """Locally optimal design as runs ((T, node), …)."""
    S = sensitivities(par_key, ic_mode, knobs, T_star, cand_temps, t_h, n_state, refine, keys)
    g = prediction(par_key, ic_mode, knobs, T_star, t_pred, T_pred, keys)[1] if crit == "c" else None
    model = InfoModel(tuple(keys), tuple(free), tuple(theta_from_knobs(*knobs)), T_star, mode, ref)
    d = optimal_design(S, cand_temps, model, crit=crit, budget=budget, max_temps=max_temps,
                       max_rep=max_rep, cand_nodes=cand_nodes, g=g)
    return to_runs(d, cand_temps)


SIM_SCREEN = 8        # exchanges simulated per move of the c-optimal-by-simulation search
SIM_CHECK = 4         # independent check: this many times the search's draws, another seed


def optimal_sim(par_key, ic_mode, knobs, T_star, t_h, n_state, refine, keys, free, mode, ref,
                cand_temps, cand_nodes, budget, max_temps, max_rep, t_pred, T_pred, sigma,
                n_draws, start, progress=None):
    """c-optimal design by simulation, from the delta-method c-optimal design `start` (runs).
    Not cached (the result is kept in the session; the progress bar needs a live call).
    Returns (runs, number of draws, RK4 steps)."""
    S = sensitivities(par_key, ic_mode, knobs, T_star, cand_temps, t_h, n_state, refine, keys)
    g = prediction(par_key, ic_mode, knobs, T_star, t_pred, T_pred, keys)[1]
    theta = theta_from_knobs(*knobs)
    model = InfoModel(tuple(keys), tuple(free), tuple(theta), T_star, mode, ref)
    sim = PredictionDraws(get_par(par_key, ic_mode), theta, keys, t_pred, T_pred, T_star, sigma,
                          len(free), budget - len(free), n_draws)
    d = optimal_design(S, cand_temps, model, crit="csim", budget=budget, max_temps=max_temps,
                       max_rep=max_rep, cand_nodes=cand_nodes, g=g, sim=sim,
                       start=from_runs(start, cand_temps), screen=SIM_SCREEN, progress=progress)
    return to_runs(d, cand_temps), sim.n_draws, sim.n_steps


@st.cache_data(show_spinner=False)
def simulated_sd(par_key, ic_mode, knobs, T_star, t_h, n_state, refine, keys, free, mode, ref,
                 t_pred, T_pred, sigma, n_draws, designs):
    """{name: simulated SD of the prediction} of designs ((name, runs), …), on draws independent
    of the search's (another seed, SIM_CHECK times as many), each with its own ν = runs − p; NaN
    for an unidentifiable design or ν ≤ 2."""
    temps = tuple(sorted({T for _, runs in designs for T, _ in runs}))
    if not temps:
        return {name: np.nan for name, _ in designs}
    S = sensitivities(par_key, ic_mode, knobs, T_star, temps, t_h, n_state, refine, keys)
    theta = theta_from_knobs(*knobs)
    model = InfoModel(tuple(keys), tuple(free), tuple(theta), T_star, mode, ref)
    par, idx, out = get_par(par_key, ic_mode), {T: j for j, T in enumerate(temps)}, {}
    for name, runs in designs:
        info = design_information(S, temps, [(idx[T], i) for T, i in runs], model)
        nu = len(runs) - len(free)
        if info is None or nu <= 2:
            out[name] = np.nan
            continue
        sim = PredictionDraws(par, theta, keys, t_pred, T_pred, T_star, sigma, len(free), nu,
                              SIM_CHECK * n_draws, seed=1)
        sim.calibrate(*info)
        out[name] = float(np.sqrt(sim.variance(*info)[0]))
    return out


def info_model_spec(ctx, Tbar):
    """(mode, ref) of the reported parameterisation used to score designs. The automatic rate
    references are design-dependent, so designs are then scored with k_ref centred at T̄."""
    if ctx.rate_mode in ("lnA", "plain"):
        return ctx.rate_mode, None
    if (ctx.rate_mode == "single" and ctx.alpha_r is not None and "kref" in ctx.free
            and {"m", "n"} & set(ctx.free)):
        a = float(ctx.alpha_r)
        return "single", (float(np.log(a)), float(np.log1p(-a)), float(Tbar))
    return "k", None


def evaluate_designs(ctx, designs, Tbar):
    """design_metrics of every design {name: runs} at the current operating point."""
    temps = tuple(sorted({T for runs in designs.values() for T, _ in runs}))
    if not temps:
        return {name: None for name in designs}
    keys = tuple(ctx.keys)
    S = sensitivities(*ctx.model_args, temps, *ctx.grid_args, keys)
    _, g = prediction(*ctx.model_args, ctx.t_pred, ctx.T_pred, keys)
    mode, ref = info_model_spec(ctx, Tbar)
    model = InfoModel(keys, tuple(ctx.free), tuple(ctx.theta), ctx.T_star, mode, ref)
    idx = {T: j for j, T in enumerate(temps)}
    return {name: design_metrics(S, temps, [(idx[T], i) for T, i in runs], model, g)
            for name, runs in designs.items()}
