"""Sidebar: the model and its operating point, shared by every tool.

Four sections, one function each:
  Model        which model, its initial condition, and how the rate parameter is expressed
               (parameterisation; the reference points are chosen on the current design)
  Parameters   the operating point: one slider per parameter, the rate as ln A and Ea
  Estimation   which parameters are estimated, and the time grid
  Prediction   the prediction target (storage condition), the noise SD σ that scales absolute
               SDs, and the parameter draws of the simulated prediction variance

render() draws them and returns a Context, the single object the page reads the model from. The
reference values of the rate (T_ref, α_r, α_s, T_r) depend on the design and on the free
parameters, so their captions are placeholders (Context.slots) that show_references() fills once
the Context is complete and the design state exists. The
SB model is always integrated in α-space (y = C0 − (C0−L0)·α); the y-space form remains in
src/model for scripts and tests.
"""

from dataclasses import dataclass, field

import streamlit as st

from ..grid import TimeGrid
from ..model import DISPLAY_NAMES, PRESETS, Preset, Slider, get_par, theta_from_knobs
from ..reparam import RATE_MODES, reported_name
from .sections.correlations import current_log_lam, evaluate, kref_text, reference_text
from .widgets import bounded_slider, seed

IC_CHOICES = {"free": "estimated (α0 is a parameter)",
              "eps": "reaction just started (α0 = ε, known)",
              "zero": "no conversion at t = 0 (α0 = 0)"}


@dataclass(frozen=True)
class Context:
    """Everything the tools need to know about the model, from the sidebar."""
    preset: Preset
    par_key: str
    ic_mode: str
    knobs: tuple                 # (m, n, L0, C0, ic, Ea, k_ref at T*)
    T_star: float                # internal base temperature of k_ref (Preset.T_star)
    grid: TimeGrid
    keys: tuple                  # estimable parameters (structural constants and ε excluded)
    free: tuple                  # the estimable parameters not held fixed
    rate_mode: str
    alpha_r: float | None
    t_pred: float
    T_pred: float
    sigma: float
    n_draws: int = 1024          # parameter draws of the simulated prediction variance
    values: dict = field(default_factory=dict)   # slider values, for captions
    error: str | None = None
    slots: dict = field(default_factory=dict, repr=False, compare=False)  # caption placeholders

    @property
    def par(self):
        return get_par(self.par_key, self.ic_mode)

    @property
    def theta(self):
        """θ with k_ref at T* (the physics; estimation may re-centre it)."""
        return theta_from_knobs(*self.knobs)

    @property
    def model_args(self):
        """Hashable model arguments of the cached computations."""
        return self.par_key, self.ic_mode, tuple(float(v) for v in self.knobs), float(self.T_star)

    @property
    def grid_args(self):
        return float(self.grid.t_h), int(self.grid.n_state), int(self.grid.refine)

    @property
    def unit(self):
        return self.preset.time_unit

    def t_label(self, what="t"):
        return f"{what} [{self.unit}]" if self.unit else what

    def name(self, key, ref=None, mode=None):
        """Plain display name of a parameter, as reported under rate mode `mode`."""
        rep = reported_name(key, mode or "k", ref) if mode else None
        if rep:
            return rep
        return self.preset.names.get(key, DISPLAY_NAMES.get(key, key))


def _number(label, key, default, **kw):
    seed(key, float(default))
    return st.number_input(label, key=key, **kw)


def _model_section(edit, slots):
    """Model menu, initial condition and rate parameterisation → (preset, ic_mode, rate_mode,
    alpha_r). slots["rate"]: placeholder of the reference values."""
    st.subheader("Model")
    seed("p:preset", next(iter(PRESETS)))
    preset = PRESETS[st.selectbox("Model", list(PRESETS), key="p:preset",
                                  format_func=lambda k: PRESETS[k].title,
                                  label_visibility="collapsed")]
    P = f"p:{preset.key}:"
    ic_mode = preset.default_ic
    if len(preset.ic_modes) > 1:
        seed(P + "ic", preset.default_ic)
        ic_mode = st.radio(
            "Initial condition", preset.ic_modes, key=P + "ic", format_func=IC_CHOICES.get,
            help="Estimated: α0 = α(0) is a free parameter. Just started: α(0) is pinned a known "
                 "small ε away from the root α = 0 of the rhs and is NOT estimated.")
    else:
        st.caption(f"Initial condition: {IC_CHOICES[ic_mode]}.")

    seed(P + "rate", preset.rate_mode)
    rate_mode = st.radio(
        "Parametrisation", list(RATE_MODES), key=P + "rate", format_func=RATE_MODES.get,
        help="How the rate parameter is expressed for estimation. Curves, fit and the "
             "uncertainty of the other parameters are unchanged; only the rate's meaning and "
             "its correlations change. Plain: A and Ea of k(T) = A·exp(−Ea/RT), with no "
             "reference point. k_ref at T_ref decouples it from Ea; a reference "
             "conversion α_r also decouples it from m and n (docs/rate-reparameterisation.md); "
             "k1 = ln A, k2 = Ea/R is AccelStab's uncentred form, as in docs/examples. The "
             "reference temperature (and conversions) are chosen on the NLS covariance of the "
             "current design.")
    alpha_r = None
    if rate_mode == "single":
        seed(P + "alpha_r_auto", True)
        if not st.checkbox("choose α_r automatically", key=P + "alpha_r_auto",
                           help="The α_r that minimises ρ(r,m)² + ρ(r,n)² for the NLS "
                                "covariance of the design; used for all three estimators."):
            alpha_r = bounded_slider(Slider(0.005, 0.995, 0.05, 0.005, "α_r",
                                            "Reference conversion: r is dα/dt at α = α_r."),
                                     P + "alpha_r", edit=edit)
    slots["rate"] = st.empty()
    return preset, ic_mode, rate_mode, alpha_r


def _parameters_section(preset, ic_mode, edit, slots):
    """One slider per parameter → (values, ic, k_ref at T*, Ea). slots["kref"]: placeholder of
    k_ref at the design's reference temperature."""
    P = f"p:{preset.key}:"
    st.subheader("Parameters")
    seed("p:edit_ranges", False)
    st.toggle("✎ Edit slider ranges", key="p:edit_ranges",
              help="Reveal a min/max input pair above every slider to rescale its range. "
                   "Changing a range clamps the slider's value into it.")
    sl, v = preset.sliders, {}
    for name in ("m", "n", "L0", "C0"):
        if name in preset.constants:
            v[name] = float(preset.constants[name])
        else:
            help_ = sl[name].help
            if name == "C0" and help_ is None:
                help_ = ("Non-degraded value: y = C0 at α = 0. Enters only the observation "
                         "operator y = C0 − (C0−L0)·α.")
            v[name] = bounded_slider(sl[name], P + name, edit=edit, help=help_)
    if preset.constants:
        st.caption("Structural constants: " + ", ".join(
            f"{DISPLAY_NAMES.get(k, k)} = {c:g}" for k, c in preset.constants.items()))
    D = v["C0"] - v["L0"]
    if ic_mode == "eps":
        ic = 10.0 ** bounded_slider(sl["log_eps"], P + "log_eps", edit=edit)
        st.caption(f"ε = {ic:.3g}:  α0 = ε  ⇔  y(0) = C0 − (C0−L0)·ε = {v['C0'] - D * ic:.6g}")
    elif ic_mode == "free":
        ic = bounded_slider(sl["alpha0"], P + "alpha0", edit=edit)
        st.caption(f"⇔ y(0) = C0 − (C0−L0)·α0 = {v['C0'] - D * ic:.4g}")
    else:
        ic = 0.0
    rate_names = ("k1", "k2") if preset.rate_inputs == "k1_k2" else ("Ea_kJ", "lnA")
    for name in rate_names:
        v[name] = bounded_slider(sl[name], P + name, edit=edit)
    kref, Ea = preset.rate_from_inputs(v, preset.T_star)
    if preset.rate_inputs == "k1_k2":
        st.caption(f"⇔ Ea = {Ea / 1e3:.4g} kJ/mol")
    slots["kref"] = st.empty()
    return v, ic, kref, Ea


DRAWS = (256, 512, 1024, 2048, 4096, 8192)


def _estimation_section(preset, keys, rate_mode, edit):
    """Fixed parameters and time grid → (free, grid)."""
    P = f"p:{preset.key}:"
    st.subheader("Estimation")
    # fixing holds the REPORTED parameter known (e.g. k1 = ln A rather than k_ref)
    st.caption("Hold parameters known (not estimated):")
    cols = st.columns(3)
    fixed = {}
    for j, k in enumerate(keys):
        seed(P + "fix_" + k, False)
        label = {"lnA": {"kref": "k1", "Ea": "k2"}, "plain": {"kref": "A"}, "single": {"kref": "r"},
                 "two": {"kref": "r"}}.get(rate_mode, {}).get(k)
        fixed[k] = cols[j % 3].checkbox(label or preset.names.get(k, DISPLAY_NAMES.get(k, k)),
                                        key=P + "fix_" + k)
    free = tuple(k for k in keys if not fixed[k])

    unit = f" [{preset.time_unit}]" if preset.time_unit else ""
    st.caption("Time grid:")
    t_h = _number(f"Study duration{unit}", P + "t_h", preset.t_h, min_value=1e-6, format="%g",
                  help="Every temperature is followed on [0, t_h]; sampling times lie on the "
                       "state grid of this interval.")
    n_state = bounded_slider(preset.n_state, P + "n_state", edit=edit,
                             help=preset.n_state.help or
                             "Resolution of the trajectory x and of the ODE penalty of the "
                             "tracking estimators: the state discretisation, independent of "
                             "how much data you have. Sampling times snap to these nodes.")
    grid = TimeGrid(float(t_h), int(n_state), preset.refine)
    st.caption(f"Δt = {grid.dt:.4g}{unit} between state nodes.")
    return free, grid


def _prediction_section(preset):
    """Prediction target, noise SD and simulation draws → (t_pred, T_pred, σ, n_draws)."""
    P = f"p:{preset.key}:"
    unit = f" [{preset.time_unit}]" if preset.time_unit else ""
    st.subheader("Prediction")
    st.caption("Target of the c-optimal designs and of the shelf-life prediction: the storage "
               "condition.")
    c1, c2 = st.columns(2)
    with c1:
        t_pred = _number(f"Prediction time{unit}", P + "t_pred", preset.t_pred, min_value=0.0,
                         format="%g")
    with c2:
        T_pred = _number("Storage temperature [°C]", P + "T_pred", preset.T_pred, step=1.0)
    sigma = _number("Measurement noise SD σ", P + "sigma", preset.sigma, min_value=0.0,
                    format="%g",
                    help="Scales absolute standard deviations (the prediction SD, the 1 SD "
                         "sensitivities); correlations do not depend on σ. The simulated "
                         "prediction variance depends on it beyond a factor σ²: the larger σ, "
                         "the wider the parameter draws and the more the model's nonlinearity "
                         "shows.")
    seed(P + "n_draws", 1024)
    n_draws = st.select_slider(
        "Parameter draws (simulated prediction variance)", DRAWS, key=P + "n_draws",
        help="Draws of the parameters from the t distribution of their NLS estimates, used by "
             "the c-optimal design by simulation: scrambled Sobol points, the same for every "
             "design compared. The search time grows linearly with the draws; its result is "
             "checked on independent draws.")
    return float(t_pred), float(T_pred), float(sigma), int(n_draws)


def render():
    """Draw the sidebar; return the Context. Call show_references(ctx) once the design state is
    initialised."""
    edit = st.session_state.get("p:edit_ranges", False)   # its toggle sits under Parameters
    slots = {}
    with st.sidebar:
        preset, ic_mode, rate_mode, alpha_r = _model_section(edit, slots)
        par = get_par("alpha", ic_mode)
        v, ic, kref, Ea = _parameters_section(preset, ic_mode, edit, slots)
        keys = tuple(k for k in par.keys if k not in preset.constants)
        free, grid = _estimation_section(preset, keys, rate_mode, edit)
        t_pred, T_pred, sigma, n_draws = _prediction_section(preset)
    knobs = (v["m"], v["n"], v["L0"], v["C0"], ic, Ea, kref)
    ctx = Context(preset=preset, par_key="alpha", ic_mode=ic_mode, knobs=knobs,
                  T_star=float(preset.T_star), grid=grid, keys=keys, free=free,
                  rate_mode=rate_mode, alpha_r=alpha_r, t_pred=t_pred, T_pred=T_pred,
                  sigma=sigma, n_draws=n_draws, values={**v, "ic": ic}, error=par.check(theta_from_knobs(*knobs)),
                  slots=slots)
    return ctx


def show_references(ctx):
    """Fill the sidebar captions that depend on the current design: the reference values of the
    rate parameterisation and k_ref at its reference temperature. Uses the same (cached)
    evaluation as the correlations of the page."""
    ev = None if ctx.error else evaluate(ctx, current_log_lam(ctx))
    ctx.slots["rate"].caption(reference_text(ctx, ev, value=False))
    ctx.slots["kref"].caption(kref_text(ctx, ev))
