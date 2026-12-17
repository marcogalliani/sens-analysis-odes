"""The Šesták–Berggren (SB) degradation model and its two equivalent parameterisations.

  "alpha" — conversion-fraction state α ∈ (0, 1) with an affine observation operator

        dα/dt = k(T; Ea, k_ref) · α^m · (1 − α)^n,            α(0) = α0
        y(t)  = (C0 − L0)(1 − α(t)) + L0  =  C0 − (C0 − L0) α(t)

      C0 and L0 appear ONLY in the observation operator; the ODE (and the tracking penalty built
      from it) depends on (k_ref, Ea, m, n, α0) alone.

  "y" — the original measured-quantity state, observed directly

        dy/dt = −k(T; Ea, k_ref) / (C0 − L0)^(m+n−1) · (C0 − y)^m · (y − L0)^n,   y(0) = Y0

Substituting y = C0 − (C0 − L0) α maps one onto the other exactly (same k), so the two give the same
trajectories; they differ only in the initial-condition parameter (α0 ↔ Y0 via
Y0 = C0 − (C0 − L0) α0) and in which variable the tracking penalty is measured in.

θ always has the layout [k_ref, Ea, m, n, L0, C0, <IC>]; only the meaning of the last slot (Y0, α0
or a fixed ε) and the roles of L0, C0 change. With m = 0 and L0 = 0 the α-model is AccelStab's
one-exponent model y = c0·(1 − (1 − k3)·t·e^{k1 − k2/T})^{1/(1 − k3)} (see ``presets``).
"""

from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

R_GAS = 8.314
CLIP = 1e-15         # relative clip off the rhs roots — tiny, so an IC ε ≥ 1e-8 away from a root is honoured
FD_TH = 1e-4         # default relative (log-parameter) FD step

PARAM_KEYS = ("kref", "Ea", "m", "n", "L0", "C0")      # the first six slots of θ


def theta_from_knobs(m, n, L0, C0, ic, Ea, kref):
    """θ = [kref, Ea, m, n, L0, C0, ic], with ic = α0 / Y0 (free IC) or ε (fixed IC)."""
    return np.array([kref, Ea, m, n, L0, C0, ic], float)


def arrhenius(theta, Tk, Tref):
    """k(T) = kref·exp(−Ea/R·(1/T − 1/Tref)).

    The rate is parametrised by kref = k(Tref), NOT by the Arrhenius pre-exponential A. The two are
    related by A = kref·exp(Ea/(R·Tref)), a nonlinear (Ea-dependent) reparametrisation, so it changes
    correlations. A is a huge extrapolation of k to 1/T → 0 and is near-perfectly confounded with Ea
    over any realistic temperature window (ρ(A, Ea) → 1); centring the rate at Tref decouples them."""
    kref, Ea = theta[0], theta[1]
    return kref * np.exp(-Ea / R_GAS * (1 / Tk - 1 / Tref))


def recentre_kref(kref_star, Ea, T_star_C, Tbar_C):
    """k(T̄) from k(T*): the same kinetics, expressed at another reference temperature."""
    return kref_star * np.exp(-Ea / R_GAS * (1 / (Tbar_C + 273.15) - 1 / (T_star_C + 273.15)))


def sb_rhs_y(y, theta, Tk, Tref):
    """Original SB rhs in the measured quantity y, which degrades from C0 towards L0.
    Elementwise in y, so it also serves as the collocation vector field on a whole trajectory.
    y = C0 is a root only for m > 0, so only then is y kept below it. The reaction is complete
    at y = L0 (for n < 1 in finite time): no rate below it, so a step cannot overshoot and go on."""
    _, _, m, n, L0, C0, _ = theta
    k = arrhenius(theta, Tk, Tref)
    hi = np.where(m > 0, C0 - CLIP * (C0 - L0), np.inf)
    yc = np.clip(y, L0 + CLIP * (C0 - L0), hi)
    rate = -k / (C0 - L0) ** (m + n - 1) * (C0 - yc) ** m * (yc - L0) ** n
    return np.where(y <= L0, 0.0, rate)


def sb_rhs_alpha(a, theta, Tk, Tref):
    """SB rhs in the conversion fraction α ∈ (0, 1): dα/dt = k·α^m·(1 − α)^n.
    Independent of C0 and L0, which live in the observation operator only. α = 0 is a root only for
    m > 0; with m = 0 the rate law is smooth there and α is not clipped from below. The reaction is
    complete at α = 1, which it reaches in finite time for n < 1: no rate at or past it (the clipped
    rate k·CLIPⁿ would otherwise drive α past 1, 1e-3·k for n = 0.2)."""
    m, n = theta[2], theta[3]
    k = arrhenius(theta, Tk, Tref)
    ac = np.clip(a, np.where(m > 0, CLIP, -np.inf), 1 - CLIP)
    return np.where(a >= 1, 0.0, k * ac ** m * (1 - ac) ** n)


def _check_y(theta):
    _, _, _, _, L0, C0, Y0 = theta
    if not (L0 < Y0 < C0):
        return (f"Need L0 < Y0 < C0 (got L0={L0:g}, Y0={Y0:g}, C0={C0:g}). The trajectory starts "
                "at y0 = Y0; at y = C0 it hits a root of the SB rhs and at y = L0 it is clipped, so "
                "outside this range the solution degenerates and the sensitivities are unreliable.")
    return None


def _check_alpha(theta):
    _, _, _, _, L0, C0, a0 = theta
    if not L0 < C0:
        return f"Need L0 < C0 (got L0={L0:g}, C0={C0:g})."
    if not 0 < a0 < 1:
        return (f"Need 0 < α0 < 1 (got α0={a0:g}). α = 0 is a root of the SB rhs: for m ≥ 1 the "
                "trajectory never leaves it, and for m < 1 it escapes through a non-Lipschitz point.")
    return None


def _fd_eps_alpha(theta, x0):
    """The α-rhs roots (0, 1) do not move with θ, so a uniform log-step is safe."""
    return np.full(len(theta), FD_TH)


def _fd_eps_y(theta, x0):
    """The y-rhs root y = C0 (present for m > 0) moves with C0. ∂Φ/∂C0 is taken at FIXED states,
    the first of which sits only C0 − x0 below the root, so the C0 step must not cross it:
    δC0 ≤ 1e-2·(C0 − x0). Same for a free Y0, whose step pushes x0 towards the root."""
    e = np.full(len(theta), FD_TH)
    if theta[2] > 0:
        d = theta[5] - x0
        e[5] = min(FD_TH, 1e-2 * d / theta[5])
        if theta[6] != 0:
            e[6] = min(FD_TH, 1e-2 * d / abs(theta[6]))
    return e


def _root_dist_alpha(x, th):
    """Distance of each α to the nearest root of the rhs (α = 0 only when m > 0)."""
    lo = x if th[2] > 0 else np.inf
    return np.minimum(lo, 1 - x)


def _root_dist_y(x, th):
    hi = th[5] - x if th[2] > 0 else np.inf
    return np.minimum(hi, x - th[4])


@dataclass(frozen=True)
class Parameterisation:
    """Everything that differs between the two equivalent SB models, and between IC modes.

      rhs(x, θ, T, Tref)  state vector field, elementwise in x
      obs(θ) → (a, c)     affine observation map  y = a + c·x
      x0(θ)               initial state
      ic_free             whether θ[6] is an estimable parameter (False: it is a fixed ε)
      xscale(θ)           state range, for the base ∂Φ/∂x FD step
      dist(x, θ)          distance of each state to the nearest rhs root (caps the ∂Φ/∂x FD step)
      fd_eps(θ, x0)       per-parameter log-FD steps, chosen so no perturbation crosses a root
      check(θ)            None if θ is admissible, else a user-facing message
      ic_desc             human-readable IC, for titles
      clamp(x, θ)         the state kept on the admissible side of completion (α ≤ 1, y ≥ L0)
                          after every integration step: a step that crosses it stops there
    """
    key: str
    title: str
    pkeys: tuple
    plabel: dict
    rhs: Callable
    obs: Callable
    x0: Callable
    ic_free: bool
    xscale: Callable
    dist: Callable
    fd_eps: Callable
    check: Callable
    ic_desc: str
    clamp: Callable = None

    @property
    def keys(self):
        """The parameters that can be estimated (everything but a fixed ε)."""
        return tuple(k for k in self.pkeys if k != "eps")


PARAMETERISATIONS = {
    "alpha": Parameterisation(
        key="alpha",
        title=r"$\dot\alpha = k\,\alpha^m(1-\alpha)^n$,  $y = C_0-(C_0-L_0)\,\alpha$",
        pkeys=("kref", "Ea", "m", "n", "L0", "C0", "alpha0"),
        plabel={"kref": r"$k_\mathrm{ref}$", "Ea": r"$E_a$", "m": "m", "n": "n",
                "L0": r"$L_0$", "C0": r"$C_0$", "alpha0": r"$\alpha_0$"},
        rhs=sb_rhs_alpha,
        obs=lambda th: (th[5], -(th[5] - th[4])),
        x0=lambda th: th[6],
        ic_free=True,
        xscale=lambda th: 1.0,
        dist=_root_dist_alpha,
        fd_eps=_fd_eps_alpha,
        check=_check_alpha,
        ic_desc=r"$\alpha_0$ estimated",
        clamp=lambda x, th: np.minimum(x, 1.0),
    ),
    "y": Parameterisation(
        key="y",
        title=r"$\dot y = -k\,(C_0-y)^m(y-L_0)^n/(C_0-L_0)^{m+n-1}$, $y$ observed",
        pkeys=("kref", "Ea", "m", "n", "L0", "C0", "Y0"),
        plabel={"kref": r"$k_\mathrm{ref}$", "Ea": r"$E_a$", "m": "m", "n": "n",
                "L0": r"$L_0$", "C0": r"$C_0$", "Y0": r"$Y_0$"},
        rhs=sb_rhs_y,
        obs=lambda th: (0.0, 1.0),
        x0=lambda th: th[6],
        ic_free=True,
        xscale=lambda th: th[5] - th[4],
        dist=_root_dist_y,
        fd_eps=_fd_eps_y,
        check=_check_y,
        ic_desc=r"$Y_0$ estimated",
        clamp=lambda x, th: np.maximum(x, th[4]),
    ),
}


# Initial-condition modes. "free": θ[6] (α0 or Y0) is an estimable parameter. The others FIX the IC
# (θ[6] = ε, never estimated) to describe a reaction that has just started at t = 0:
#   "eps"         α-model: α(0) = ε               ⇔  y(0) = C0 − (C0 − L0)·ε
#                 y-model: y(0) = C0 − ε          ⇔  α(0) = ε / (C0 − L0)
#   "eps_matched" y-model: y(0) = C0 − (C0 − L0)·ε ⇔  α(0) = ε   — the y-model constraint that
#                 carries EXACTLY the α-model's "eps" information (α-model: same as "eps").
#   "zero"        α(0) = 0 ⇔ y(0) = C0, no conversion at t = 0. Only admissible for m = 0, where
#                 α = 0 is not a root of the rate law (AccelStab's model).
# "eps" in the two models are DIFFERENT constraints: they differ by whether the gap from the root
# scales with C0 − L0. With a free IC the two models are a reparametrisation of each other; once the
# IC is fixed they are only equivalent with the matched y-model constraint.
IC_MODES = ("free", "eps", "eps_matched", "zero")


def _check_eps(theta, *, upper):
    _, _, _, _, L0, C0, e = theta
    if not L0 < C0:
        return f"Need L0 < C0 (got L0={L0:g}, C0={C0:g})."
    if not 0 < e < upper(theta):
        return f"Need 0 < ε < {upper(theta):g} (got ε={e:g})."
    return None


def _check_zero(theta):
    _, _, m, _, L0, C0, _ = theta
    if not L0 < C0:
        return f"Need L0 < C0 (got L0={L0:g}, C0={C0:g})."
    if m != 0:
        return (f"The initial condition α(0) = 0 needs m = 0 (got m={m:g}): for m > 0, α = 0 is a "
                "root of the rate law and the reaction never starts.")
    return None


def get_par(par_key, ic_mode="free"):
    """The parameterisation `par_key` with the initial-condition mode `ic_mode` (see IC_MODES)."""
    base = PARAMETERISATIONS[par_key]
    if ic_mode == "free":
        return base
    check = None
    if ic_mode == "zero":
        if par_key == "alpha":
            x0 = lambda th: np.zeros_like(np.asarray(th[6], float))
            desc = r"$\alpha_0=0$ fixed"
        else:
            x0 = lambda th: th[5] + 0.0 * np.asarray(th[6], float)
            desc = r"$Y_0=C_0$ fixed"
        check = _check_zero
    elif par_key == "alpha":                                 # "eps" and "eps_matched" coincide
        x0, upper = (lambda th: th[6]), (lambda th: 1.0)
        desc = r"$\alpha_0=\varepsilon$ fixed"
    elif ic_mode == "eps":
        x0, upper = (lambda th: th[5] - th[6]), (lambda th: th[5] - th[4])
        desc = r"$Y_0=C_0-\varepsilon$ fixed"
    elif ic_mode == "eps_matched":
        x0, upper = (lambda th: th[5] - (th[5] - th[4]) * th[6]), (lambda th: 1.0)
        desc = r"$Y_0=C_0-(C_0-L_0)\,\varepsilon$ fixed ($\equiv\alpha_0=\varepsilon$)"
    else:
        raise ValueError(f"unknown IC mode {ic_mode!r}")
    if check is None:
        check = lambda th: _check_eps(th, upper=upper)
    return replace(base, pkeys=base.pkeys[:6] + ("eps",),
                   plabel={**base.plabel, "eps": r"$\varepsilon$"},
                   x0=x0, ic_free=False, ic_desc=desc, check=check)
