"""Invariants of the core library. Run with `python -m pytest tests` or `python tests/test_core.py`.

The reference numbers of test_r_example_* are the output of docs/examples/opt_designs.R
(set.seed(123), everything before the simulation part).
"""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.design import (InfoModel, PredictionDraws, design_information,  # noqa: E402
                        design_metrics, design_sensitivities, efficiency_table, factorial,
                        from_runs, optimal_design, prediction_sensitivity, runs_from_schedule,
                        to_runs)
from src.estimators import correlation_matrices, fisher_bm, outputs  # noqa: E402
from src.grid import TimeGrid, obs_operators  # noqa: E402
from src.model import PRESETS, get_par, theta_from_knobs  # noqa: E402
from src.model.solve import batch_states, final_states  # noqa: E402
from src.numerics import corr, log_fd  # noqa: E402

SB_KNOBS = (0.7, 1.3, 0.2, 1.0, 1e-3, 50e3, 2.5)          # m n L0 C0 ε Ea k_ref
TEMPS = (5.0, 17.0, 29.0, 37.0)
OBS = tuple((0, 3, 7, 12, 19) for _ in TEMPS)


def _sb(par_key="alpha", ic="eps"):
    return get_par(par_key, ic), theta_from_knobs(*SB_KNOBS)


def test_tracking_estimators_converge_to_nls():
    par, th = _sb()
    res = correlation_matrices(par, th, TEMPS, np.mean(TEMPS), TimeGrid(8.0, 20), OBS, 1e7,
                               par.keys, par.keys)
    assert np.abs(res.corrs[1] - res.corrs[0]).max() < 1e-3
    assert np.abs(res.corrs[2] - res.corrs[0]).max() < 1e-3


def test_k_ref_reference_temperature_decorrelates_it_from_ea():
    """Mode k reports k_ref at the T_ref that zeroes ρ(k_ref, Ea) for NLS; single/two with nothing
    to re-express fall back to it; with Ea fixed there is no reference."""
    par, th = _sb()
    keys = list(par.keys)
    args = (par, th, TEMPS, np.mean(TEMPS), TimeGrid(8.0, 20), OBS, 1.0, keys)
    res = correlation_matrices(*args, keys, "k")
    assert res.mode == "k" and res.ref[:2] == (0.0, 0.0) and res.T_k == res.ref[2]
    ik, iE = keys.index("kref"), keys.index("Ea")
    assert abs(res.corrs[0][ik, iE]) < 1e-10
    assert abs(res.ref[2] - np.mean(TEMPS)) > 0.1        # not simply the mean temperature
    no_shape = [k for k in keys if k not in ("m", "n")]
    fb = correlation_matrices(*args, no_shape, "single")
    assert fb.mode == "k" and abs(fb.corrs[0][no_shape.index("kref"), no_shape.index("Ea")]) < 1e-10
    no_ea = [k for k in keys if k != "Ea"]
    assert correlation_matrices(*args, no_ea, "k").ref is None


def test_alpha_and_y_models_agree_with_rescaled_lambda():
    """Same parameters (fixed matched IC): λ_α = λ_y·(C0 − L0)² gives the same three estimators."""
    grid, lam_y, D = TimeGrid(8.0, 20), 2.0, SB_KNOBS[3] - SB_KNOBS[2]
    pa, th = _sb("alpha", "eps")
    py, _ = _sb("y", "eps_matched")
    ra = correlation_matrices(pa, th, TEMPS, np.mean(TEMPS), grid, OBS, lam_y * D ** 2,
                              pa.keys, pa.keys)
    ry = correlation_matrices(py, th, TEMPS, np.mean(TEMPS), grid, OBS, lam_y, py.keys, py.keys)
    # NLS is exact; the tracking blocks agree to the finite-difference noise level (~7e-5 here,
    # identical in the pre-refactor single-file implementation)
    assert np.abs(ra.corrs[0] - ry.corrs[0]).max() < 1e-8
    for ca, cy in zip(ra.corrs[1:], ry.corrs[1:]):
        assert np.abs(ca - cy).max() < 2e-4


def test_batched_fisher_matches_per_trajectory_definition():
    """fisher_bm (batched sensitivities of every node) = finite differences of the predicted data
    z*(θ) integrated one temperature at a time (estimators.nls.outputs), for both models."""
    for par_key, ic in (("alpha", "eps"), ("y", "eps"), ("alpha", "free")):
        par, th = _sb(par_key, ic)
        grid = TimeGrid(8.0, 20)
        Os = obs_operators(grid.n_state, OBS, len(TEMPS))
        cols = [par.pkeys.index(k) for k in par.keys]
        S = log_fd(lambda t: outputs(par, t, TEMPS, np.mean(TEMPS), grid, Os), th, cols,
                   par.fd_eps(th, par.x0(th)))
        B, _ = fisher_bm(par, th, TEMPS, np.mean(TEMPS), grid, OBS, par.keys)
        assert np.allclose(B, S.T @ S, rtol=1e-8, atol=1e-12)
        Sn = design_sensitivities(par, th, TEMPS, np.mean(TEMPS), grid, par.keys)
        s = np.array([Sn[k, i] for k, nodes in enumerate(OBS) for i in nodes])
        assert np.allclose(s.T @ s, B, rtol=1e-12, atol=1e-14)


def test_presets_define_every_equation():
    """Preset.equations covers every rate parameterisation and IC mode, with balanced braces."""
    from src.reparam import RATE_MODES
    for p in PRESETS.values():
        eq = p.equations
        assert set(eq["model"]) == set(RATE_MODES) == set(eq["reported"]), p.key
        assert set(p.ic_modes) <= set(eq["ic"]), p.key
        lines = ([eq["sliders"], eq["observation"]] + list(eq["ic"].values())
                 + [x for v in eq["model"].values() for x in v]
                 + [x for v in eq["reported"].values() for x in v])
        for line in lines:
            assert line.count("{") == line.count("}"), (p.key, line)
            assert line.count(r"\left") == line.count(r"\right"), (p.key, line)


def test_replicates_add_information():
    par, th = _sb()
    grid = TimeGrid(8.0, 20)
    twice = tuple(nodes + nodes for nodes in OBS)
    B1, _ = fisher_bm(par, th, TEMPS, np.mean(TEMPS), grid, OBS, par.keys)
    B2, _ = fisher_bm(par, th, TEMPS, np.mean(TEMPS), grid, twice, par.keys)
    assert np.allclose(B2, 2 * B1, rtol=1e-12)


# ── the R example (docs/examples/opt_designs.R) ───────────────────────────────────────────────
def _accelstab():
    p = PRESETS["accelstab"]
    kref, Ea = p.rate_from_inputs({"k1": 45.0, "k2": 12900.0}, p.T_star)
    th = theta_from_knobs(0.0, 3.0, 0.0, 100.0, 0.0, Ea, kref)
    return p, get_par("alpha", "zero"), th, TimeGrid(0.5, 7, p.refine), ("kref", "Ea", "n", "C0")


def test_r_example_nls_matches_closed_form():
    p, par, th, grid, keys = _accelstab()
    sched = factorial(*p.benchmarks["DOE1"])
    runs = runs_from_schedule(sorted(sched), sched, grid)
    temps = sorted({T for T, _ in runs})
    obs = tuple(tuple(i for T2, i in runs if T2 == T) for T in temps)
    res = correlation_matrices(par, th, temps, p.T_star, grid, obs, 1.0, keys, keys, "lnA")
    k1, k2, k3, c0 = 45.0, 12900.0, 3.0, 100.0
    t = np.array([grid.node_times([i])[0] for _, i in runs])
    K = np.array([T for T, _ in runs]) + 273.15
    a, e = 1 / (1 - k3), np.exp(k1 - k2 / K)
    u = 1 - (1 - k3) * t * e
    J = np.column_stack([u ** a, -c0 * t * e * u ** (a - 1), c0 * t * e * u ** (a - 1) / K,
                         c0 * u ** a * (a ** 2 * np.log(u) + a * t * e / u)])
    C = corr(np.linalg.inv(J.T @ J))[np.ix_([1, 2, 3, 0], [1, 2, 3, 0])]   # → (k1, k2, k3, c0)
    assert np.abs(res.corrs[0] - C).max() < 1e-6


def test_plain_arrhenius_matches_accelstab_correlations():
    """(ln A, ln Ea) is (k1, k2) up to per-parameter scale, so all three estimators agree."""
    p, par, th, grid, keys = _accelstab()
    sched = factorial(*p.benchmarks["DOE1"])
    runs = runs_from_schedule(sorted(sched), sched, grid)
    temps = sorted({T for T, _ in runs})
    obs = tuple(tuple(i for T2, i in runs if T2 == T) for T in temps)
    plain, accel, k = (correlation_matrices(par, th, temps, p.T_star, grid, obs, 1.0, keys, keys,
                                            mode) for mode in ("plain", "lnA", "k"))
    assert plain.mode == "plain" and plain.ref is None
    for Cp, Ca in zip(plain.corrs, accel.corrs):
        assert np.abs(Cp - Ca).max() < 1e-8
    assert abs(plain.corrs[0][0, 1]) > 0.99 > abs(k.corrs[0][0, 1])     # ρ(A, Ea) vs ρ(k_ref, Ea)


R_DESIGNS = {   # (°C, month): runs; R files the time-0 runs under 5 °C
    "D": {(0, 0): 7, (10, 6): 5, (15, 6): 2, (30, 1): 5, (35, 1): 2, (35, 6): 7},
    "A": {(0, 0): 3, (10, 6): 5, (15, 6): 2, (30, 1): 9, (35, 6): 9},
    "c": {(0, 0): 1, (15, 6): 16, (20, 6): 1, (30, 1): 8, (30, 6): 2},
}
R_EFFICIENCY = {   # design: (D, A, c), round(efficiency, 3)
    "DOE1": (0.693, 0.332, 0.296), "DOE2": (0.707, 0.414, 0.281), "D_opt": (1.000, 0.862, 0.602),
    "A_opt": (0.917, 1.000, 0.572), "c_opt": (0.546, 0.420, 1.000),
}


def test_r_example_optimal_designs_and_efficiencies():
    p, par, th, grid, keys = _accelstab()
    cand = tuple(float(T) for T in range(5, 36, 5))
    S = design_sensitivities(par, th, cand, p.T_star, grid, keys)
    _, g = prediction_sensitivity(par, th, 3.0, 5.0, p.T_star, keys)
    model = InfoModel(keys, keys, tuple(th), p.T_star, "lnA")
    designs = {}
    for crit, ref in R_DESIGNS.items():
        runs = to_runs(optimal_design(S, cand, model, crit=crit, budget=28, max_temps=7, g=g),
                       cand)
        got = {}
        for T, i in runs:
            key = (0, 0) if i == 0 else (int(T), i)
            got[key] = got.get(key, 0) + 1
        assert got == ref, (crit, got)
        designs[f"{crit}_opt"] = runs
    for name in ("DOE1", "DOE2"):
        sched = factorial(*p.benchmarks[name])
        designs[name] = runs_from_schedule(sorted(sched), sched, grid)
    idx = {T: j for j, T in enumerate(cand)}
    metrics = {n: design_metrics(S, cand, [(idx[T], i) for T, i in designs[n]], model, g)
               for n in R_EFFICIENCY}
    for row in efficiency_table(metrics, len(keys), sigma=5.0):
        ref = R_EFFICIENCY[row["design"]]
        assert np.allclose((row["D-eff"], row["A-eff"], row["c-eff"]), ref, atol=6e-4), row


# ── c-optimal design by simulation (src.design.simulation) ───────────────────────────────────
def test_final_states_fast_path_matches_batch_states():
    rng = np.random.default_rng(0)
    for ic, knobs in (("eps", SB_KNOBS), ("free", (0.7, 0.3, 0.2, 1.0, 0.05, 50e3, 2.5)),
                      ("zero", (0.0, 3.0, 0.0, 100.0, 0.0, 50e3, 2.5))):
        par, th = get_par("alpha", ic), theta_from_knobs(*knobs)
        thetas = np.repeat(th[:, None], 500, axis=1)
        thetas[:6] *= np.exp(0.3 * rng.standard_normal((6, 500)))
        Tk = np.full(500, 278.15)
        ref = batch_states(par, thetas, Tk, 294.15, np.linspace(0, 16, 101), np.array([0, 100]))
        assert np.abs(final_states(par, thetas, Tk, 294.15, 16.0, 100) - ref[-1]).max() < 1e-12


def _r_doe1_information():
    p, par, th, grid, keys = _accelstab()
    sched = factorial(*p.benchmarks["DOE1"])
    runs = runs_from_schedule(sorted(sched), sched, grid)
    temps = tuple(sorted({T for T, _ in runs}))
    S = design_sensitivities(par, th, temps, p.T_star, grid, keys)
    _, g = prediction_sensitivity(par, th, 3.0, 5.0, p.T_star, keys)
    model = InfoModel(keys, keys, tuple(th), p.T_star, "lnA")
    idx = [(temps.index(T), i) for T, i in runs]
    return p, par, th, keys, design_information(S, temps, idx, model), \
        design_metrics(S, temps, idx, model, g)["cvar"]


def test_simulated_prediction_variance_is_the_delta_method_when_linear():
    """With little noise the prediction is linear over the draws: Var = σ²gᵀM⁻¹g for Gaussian
    draws, and ν/(ν − 2) times that for t_ν draws."""
    p, par, th, keys, info, cvar = _r_doe1_information()
    sigma, nu = 0.05, 24
    for df, factor in ((None, 1.0), (nu, nu / (nu - 2))):
        sim = PredictionDraws(par, th, keys, 3.0, 5.0, p.T_star, sigma, len(keys), df, 4096)
        sim.calibrate(*info)
        ratio = sim.variance(*info)[0] / (sigma ** 2 * cvar)
        assert abs(ratio / factor - 1) < 0.01, (df, ratio)


def test_simulated_c_optimal_search_never_worsens_its_start():
    p, par, th, grid, keys = _accelstab()
    cand = tuple(float(T) for T in range(5, 36, 5))
    S = design_sensitivities(par, th, cand, p.T_star, grid, keys)
    _, g = prediction_sensitivity(par, th, 3.0, 5.0, p.T_star, keys)
    model = InfoModel(keys, keys, tuple(th), p.T_star, "lnA")
    kw = dict(budget=28, max_temps=7, g=g)
    start = optimal_design(S, cand, model, crit="c", **kw)
    assert from_runs(to_runs(start, cand), cand) == start
    sim = PredictionDraws(par, th, keys, 3.0, 5.0, p.T_star, 5.0, len(keys), 28 - len(keys), 512)
    seen = []
    best = optimal_design(S, cand, model, crit="csim", sim=sim, start=start,
                          progress=lambda f, text: seen.append(f), **kw)
    assert len(best) == 28 and seen and all(0 <= f <= 1 for f in seen)
    v = [sim.variance(*design_information(S, cand, d, model))[0] for d in (start, best)]
    assert v[1] <= v[0]


# ── local sensitivity analysis (src.sensitivity) ──────────────────────────────────────────────
def _accelstab_closed_form(t, T, k1=45.0, k2=12900.0, k3=3.0, c0=100.0):
    """y(t) of AccelStab's model and ∂y/∂(k1, k2, k3, c0) (absolute derivatives)."""
    K = T + 273.15
    a, e = 1 / (1 - k3), np.exp(k1 - k2 / K)
    u = 1 - (1 - k3) * t * e
    J = np.column_stack([-c0 * t * e * u ** (a - 1), c0 * t * e * u ** (a - 1) / K,
                         c0 * u ** a * (a ** 2 * np.log(u) + a * t * e / u), u ** a])
    return c0 * u ** a, J


def test_trajectory_sensitivities_match_closed_form():
    """∂y/∂ln θ along whole trajectories, re-expressed as (k1, k2) = (ln A, Ea/R) with relative
    steps, = the closed-form derivatives × (|k1|, k2, k3, c0); the state output has no C0."""
    from src.model import trajectory_sensitivities
    from src.sensitivity import reported
    p, par, th, _, keys = _accelstab()
    temps, t = (5.0, 25.0, 35.0), np.linspace(0.0, 0.5, 1001)
    y, S = trajectory_sensitivities(par, th, temps, p.T_star, t, keys)
    S = reported(S, keys, th, p.T_star, "lnA")
    for k, T in enumerate(temps):
        yc, J = _accelstab_closed_form(t, T)
        Jr = J * np.array([45.0, 12900.0, 3.0, 100.0])
        assert np.abs(y[k] - yc).max() < 1e-8 * 100
        assert np.abs(S[k] - Jr).max() < 1e-7 * np.abs(Jr).max()
    _, Sx = trajectory_sensitivities(par, th, temps, p.T_star, t, keys, output="x")
    assert np.all(Sx[..., keys.index("C0")] == 0)


def test_sensitivities_reexpressed_from_any_base_temperature():
    """Sensitivities computed with k_ref at T* and re-expressed at T_ref (rate_jacobian) = those
    computed directly with k_ref at T_ref: the section caches them independently of the design."""
    from src.model import recentre_kref, trajectory_sensitivities
    from src.sensitivity import reported
    par, th = _sb()
    keys, t, T_star, T_ref = par.keys, np.linspace(0.0, 8.0, 401), 21.0, 13.0
    _, S = trajectory_sensitivities(par, th, TEMPS, T_star, t, keys)
    th_r = th.copy()
    th_r[0] = recentre_kref(th[0], th[1], T_star, T_ref)
    _, S_r = trajectory_sensitivities(par, th_r, TEMPS, T_ref, t, keys)
    for ref, T_to in (((0.0, 0.0, T_ref), None), (None, T_ref)):
        S_k = reported(S, keys, th, T_star, "k", ref, T_to)
        assert np.abs(S_k - S_r).max() < 1e-7 * np.abs(S_r).max()


def test_reaction_stops_at_completion_for_n_below_one():
    """For n < 1, α reaches 1 in finite time, t_c = (1 − α0)^(1−n)/((1 − n)·k) for m = 0, and
    stays there: the state never overshoots (y never falls below L0), and after completion every
    sensitivity is exactly zero instead of an integration artefact."""
    from src.model import trajectory_sensitivities
    n, k, eps = 0.5, 0.5, 1e-3
    th = theta_from_knobs(0.0, n, 0.2, 1.0, eps, 50e3, k)           # k_ref = k at T = T_ref
    t = np.linspace(0.0, 8.0, 801)
    for key in ("alpha", "y"):
        par = get_par(key, "eps")
        y, _ = trajectory_sensitivities(par, th, [21.0], 21.0, t, par.keys)
        assert y.min() >= 0.2 - 1e-12 and y.max() <= 1.0
    par = get_par("alpha", "eps")
    a, Sx = trajectory_sensitivities(par, th, [21.0], 21.0, t, par.keys, output="x")
    u = (1 - eps) ** (1 - n) - (1 - n) * k * t
    exact = np.where(u > 0, 1 - np.clip(u, 0, None) ** (1 / (1 - n)), 1.0)
    t_c = (1 - eps) ** (1 - n) / ((1 - n) * k)
    assert a.max() <= 1.0 and np.abs(a[0] - exact).max() < 1e-3
    done = t > t_c + 0.05
    assert np.all(a[0, done] == 1.0) and np.all(Sx[0, done] == 0.0)


def test_substeps_integrate_finely_and_return_the_coarse_nodes():
    """trajectory_sensitivities with s RK4 substeps per output interval = the s-times finer grid
    read at every s-th node."""
    from src.model import trajectory_sensitivities
    par, th = _sb()
    t = np.linspace(0.0, 8.0, 41)
    v, S = trajectory_sensitivities(par, th, TEMPS, 21.0, t, par.keys, substeps=4)
    vf, Sf = trajectory_sensitivities(par, th, TEMPS, 21.0, np.linspace(0.0, 8.0, 161), par.keys)
    assert np.allclose(v, vf[:, ::4], rtol=0, atol=1e-14)
    assert np.allclose(S, Sf[:, ::4], rtol=1e-12, atol=1e-14)


def _run_rows(par, th, T_base, grid, keys):
    S = design_sensitivities(par, th, TEMPS, T_base, grid, keys)
    return np.array([S[k, i] for k, nodes in enumerate(OBS) for i in nodes])


def test_section_covariance_is_the_correlations_nls_covariance():
    """The section's glue: run sensitivities computed with k_ref at T*, re-expressed with the
    (mode, ref, T_to) that `reporting` reads off the correlations, give σ²(SᵀS)⁻¹ = the NLS
    covariance of correlation_matrices (computed with k_ref at T̄), in every rate mode and when
    there is no reference to choose (Ea fixed)."""
    from src.model import recentre_kref
    from src.sensitivity import nls_covariance, reported, reporting
    par, th = _sb()
    keys, grid, T_star, Tbar = list(par.keys), TimeGrid(8.0, 20), 21.0, float(np.mean(TEMPS))
    th_c = th.copy()
    th_c[0] = recentre_kref(th[0], th[1], T_star, Tbar)
    S_runs = _run_rows(par, th, T_star, grid, keys)
    no_ea = [k for k in keys if k != "Ea"]
    for rate_mode, free in (("k", keys), ("single", keys), ("two", keys), ("plain", keys),
                            ("lnA", keys), ("k", no_ea)):
        res = correlation_matrices(par, th_c, TEMPS, Tbar, grid, OBS, 1.0, keys, free, rate_mode)
        mode, ref, T_to = reporting(rate_mode, res, Tbar)
        fi = [keys.index(k) for k in free]
        Sig = nls_covariance(reported(S_runs, keys, th, T_star, mode, ref, T_to)[:, fi], 0.1)
        C = 0.01 * res.covs[0]
        sd = np.sqrt(np.diag(C))
        assert np.abs((Sig - C) / np.outer(sd, sd)).max() < 1e-6, (rate_mode, free)
    assert reporting("k", None, Tbar) == ("k", None, Tbar)          # correlations unavailable


def test_correlated_effects_and_variance_explained():
    """1 SD: e_j = (Σs)_j/σ_j and V = sᵀΣs. |e_j| ≤ √V; independent estimates give σ_j·s_j and the
    shares; every parameter but the re-expressed rate keeps its effect across rate modes; at the
    runs each free parameter explains 1/p of the variance of the fitted values."""
    from src.model import trajectory_sensitivities
    from src.sensitivity import (correlated_effects, cumulative_shares, nls_covariance, reported,
                                 shares, summary)
    par, th = _sb()
    keys, grid = list(par.keys), TimeGrid(8.0, 20)
    t = np.linspace(0.0, 8.0, 201)
    _, S = trajectory_sensitivities(par, th, TEMPS, 21.0, t, keys)
    S_runs = _run_rows(par, th, 21.0, grid, keys)
    out = {}
    for mode, T_to in (("k", float(np.mean(TEMPS))), ("lnA", None), ("plain", None)):
        Sig = nls_covariance(reported(S_runs, keys, th, 21.0, mode, None, T_to), 0.02)
        E, V = correlated_effects(reported(S, keys, th, 21.0, mode, None, T_to), Sig)
        assert np.all(np.abs(E) <= np.sqrt(V)[..., None] * (1 + 1e-9) + 1e-15)
        out[mode] = E
        E_r, V_r = correlated_effects(reported(S_runs, keys, th, 21.0, mode, None, T_to), Sig)
        assert np.allclose((E_r ** 2).sum(0) / V_r.sum(), 1 / len(keys))      # 1/p at the runs
    other = [keys.index(k) for k in keys if k != "kref"]
    for mode in ("lnA", "plain"):
        assert np.allclose(out[mode][..., other], out["k"][..., other], rtol=1e-6, atol=1e-12)
    D = np.diag([0.04, 0.01, 0.09, 0.0025, 0.0001, 0.0004])
    E, V = correlated_effects(S, D)
    assert np.allclose(E, S * np.sqrt(np.diag(D)))
    assert np.allclose(shares(E, V), shares(E), equal_nan=True)
    assert np.allclose(cumulative_shares(t, E, V), cumulative_shares(t, E), equal_nan=True)
    sm, sm_i = summary(t, E, V), summary(t, E)
    assert np.allclose(sm["share"], sm_i["share"]) and np.isclose(sm["share"].sum(), 1.0)
    assert nls_covariance(S_runs[:3], 0.02) is None                 # fewer runs than parameters


def test_local_shares_and_summaries():
    """Shares add up to 1, the cumulative share at the end of the window is the window share, and
    with unit perturbations the shares at the runs are diag M / tr M of the NLS information."""
    from src.model import design_sensitivities, trajectory_sensitivities
    from src.sensitivity import cumulative_shares, run_summary, shares, summary
    par, th = _sb()
    keys, grid = par.keys, TimeGrid(8.0, 20)
    t, _ = grid.fine()
    _, S = trajectory_sensitivities(par, th, TEMPS, np.mean(TEMPS), t, keys)
    pi, Pi = shares(S), cumulative_shares(t, S)
    assert np.allclose(np.nansum(pi, -1)[np.isfinite(pi).all(-1)], 1.0)
    assert np.isnan(Pi[:, 0]).all() and np.allclose(Pi[:, 1:].sum(-1), 1.0)
    sm = summary(t, S)
    assert np.allclose(Pi[:, -1], sm["share_T"]) and np.isclose(sm["share"].sum(), 1.0)
    j = np.abs(S).reshape(-1, len(keys)).argmax(0)
    assert np.allclose(np.abs(sm["peak"]), np.abs(S).reshape(-1, len(keys))[j, range(len(keys))])
    E_runs = np.array([S[k, i * grid.refine] for k, nodes in enumerate(OBS) for i in nodes])
    Sn = design_sensitivities(par, th, TEMPS, np.mean(TEMPS), grid, keys)
    s = np.array([Sn[k, i] for k, nodes in enumerate(OBS) for i in nodes])
    assert np.allclose(E_runs, s, rtol=1e-10, atol=1e-14)        # same steps, same grid
    M = s.T @ s
    share, rms = run_summary(E_runs)
    assert np.allclose(share, np.diag(M) / np.trace(M))
    assert np.allclose(rms, np.sqrt(np.diag(M) / len(s)))


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
