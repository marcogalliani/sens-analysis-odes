"""Re-expressions of the rate parameter. See docs/rate-reparameterisation.md.

All estimators work in log-parameters with the rate k_ref = k(T_base) at some base temperature.
The REPORTED rate parameter can be

  "plain"   plain Arrhenius (A, Ea), k(T) = A·exp(−Ea/(R T)): no reference temperature or
            conversion, A is the rate extrapolated to 1/T = 0;
  "k"       k_ref = k(T_ref) at the reference temperature T_ref that zeroes ρ(k_ref, Ea) (centred
            Arrhenius; the design's mean temperature T̄ is the classical approximation);
  "single"  r = k·α_rᵐ·(1 − α_r)ⁿ, the rate at a reference conversion α_r (and temperature T_r);
  "two"     r = k·α_rᵐ·(1 − α_s)ⁿ with two references chosen to zero ρ(r, m) and ρ(r, n) exactly;
  "lnA"     AccelStab's (k1, k2) = (ln A, Ea/R), k(T) = exp(k1 − k2/T): the uncentred form used in
            docs/examples, where ρ(k1, k2) → 1.

Why references help: ln(dα/dt) = ln k + m·ln α + n·ln(1−α) is a regression whose "covariates"
ln α, ln(1−α) are negative everywhere on (0, 1), so k is the rate extrapolated to αᵐ = (1−α)ⁿ = 1,
which no conversion reaches, and k compensates every change of m or n. Expressing the rate at
reference conversions inside the data is the same model (same curves, same fit, same Var m, Var n,
ρ(m, n)) with the rate parameter defined where the data are — exactly like centring k_ref at T̄.

Every estimator's (B, M) transforms with A = ∂ln θ_base/∂ln θ_reported as AᵀBA, AᵀMA (all blocks
are built from first derivatives), so each re-expression is exact for all three estimators, and
"fix the rate" means fixing the REPORTED rate: restrict after transforming.
"""

import numpy as np

from .model.sb import R_GAS
from .numerics import corr, sandwich_cov

RATE_MODES = {
    "plain": "plain parametrisation (A, Ea)",
    "k": "reference temperature",
    "single": "reference temperature + single reference coversion rate",
    "two": "reference temperature + two reference coversion rates",
    "lnA": "AccelStab parametrisation",
}


def ea_coef(Ea, T_from_C, T_to_C):
    """∂ln k(T_from)/∂ln Ea at fixed k(T_to): −(Ea/R)(1/T_from − 1/T_to)."""
    return -(Ea / R_GAS) * (1 / (np.asarray(T_from_C, float) + 273.15)
                            - 1 / (np.asarray(T_to_C, float) + 273.15))


def ln_A(kref, Ea, T_base_C):
    """k1 = ln A from k_ref = k(T_base)."""
    return float(np.log(kref) + Ea / (R_GAS * (T_base_C + 273.15)))


def rate_jacobian(keys, theta, T_base_C, mode="k", ref=None, T_to_C=None):
    """A = ∂ln θ_base/∂ln θ_reported over `keys`, θ_base having k_ref = θ[0] = k(T_base_C).

      "k"             re-centre at T_to_C, or at ref[2] when a reference is given (identity if
                      neither): ln k(T_base) = ln k(T_to) + c_E·ln Ea
      "single"/"two"  ref = (a, b, T_r), a = ln α_r, b = ln(1 − α_s), T_r in °C:
                      ln k(T_base) = ln r − m·a − n·b + c_E(T_r)·ln Ea
      "plain"         ln k(T_base) = ln A − Ea/(R T_base)
      "lnA"           ln k(T_base) = k1 − k2/T_base: relative steps dk1/|k1| and d ln k2"""
    keys = list(keys)
    A = np.eye(len(keys))
    if "kref" not in keys:
        return A
    ik = keys.index("kref")
    iE = keys.index("Ea") if "Ea" in keys else None
    Ea = theta[1]
    if mode == "plain":
        if iE is not None:
            A[ik, iE] = -Ea / (R_GAS * (T_base_C + 273.15))
    elif mode == "lnA":
        A[ik, ik] = max(abs(ln_A(theta[0], Ea, T_base_C)), 1e-12)
        if iE is not None:
            A[ik, iE] = -Ea / (R_GAS * (T_base_C + 273.15))
    elif mode in ("single", "two") and ref is not None:
        if "m" in keys:
            A[ik, keys.index("m")] = -theta[2] * ref[0]
        if "n" in keys:
            A[ik, keys.index("n")] = -theta[3] * ref[1]
        if iE is not None:
            A[ik, iE] = ea_coef(Ea, T_base_C, ref[2])
    elif mode == "k" and ref is not None and iE is not None:
        A[ik, iE] = ea_coef(Ea, T_base_C, ref[2])
    elif T_to_C is not None and iE is not None:
        A[ik, iE] = ea_coef(Ea, T_base_C, T_to_C)
    return A


def rate_jacobian_batch(keys, theta, T_base_C, Tbars, mode="k", ref=None):
    """rate_jacobian for a batch of designs with mean temperatures Tbars, (B, P, P). Only the
    centred "k" mode depends on the design (through T̄); the others are the same for every design."""
    Tbars = np.atleast_1d(np.asarray(Tbars, float))
    if mode == "k" or (mode in ("single", "two") and ref is None):
        A = np.broadcast_to(np.eye(len(keys)), (len(Tbars), len(keys), len(keys))).copy()
        if "kref" in keys and "Ea" in keys:
            A[:, keys.index("kref"), keys.index("Ea")] = ea_coef(theta[1], T_base_C, Tbars)
        return A
    A = rate_jacobian(keys, theta, T_base_C, mode, ref)
    return np.broadcast_to(A, (len(Tbars),) + A.shape).copy()


def restricted_cov(B, M, A, keys, free):
    """Sandwich covariance of the FREE parameters after re-expressing all `keys` with A."""
    fi = [list(keys).index(k) for k in free]
    Bt, Mt = A.T @ B @ A, A.T @ M @ A
    return sandwich_cov(Bt[np.ix_(fi, fi)], Mt[np.ix_(fi, fi)])


def reported_name(key, mode, ref=None):
    """Name of the reported parameter in slot `key` ("r", "A", "k1", "k2" or None for unchanged)."""
    if key == "kref" and mode in ("single", "two") and ref is not None:
        return "r"
    if mode == "plain":
        return "A" if key == "kref" else None
    if mode == "lnA":
        return {"kref": "k1", "Ea": "k2"}.get(key)
    return None


def choose_reference(Sig, free, theta, mode, alpha_r=None, Tbar_C=None):
    """Reference (ln α_r, ln(1−α_s), T_r °C) for the rate parameter, or None (no reference).

    Sig: covariance of the FREE parameters in the k(T̄) parameterisation. k: the temperature
    T_ref that zeroes ρ(k_ref, Ea), returned as (0, 0, T_ref); None when k_ref or Ea is fixed (no
    correlation to zero). In ∂ln θ'/∂ln θ the rate
    row is ln r = ln k + c_m·ln m + c_n·ln n + c_E·ln Ea (locally), c_m = m·a, c_n = n·b,
    c_E = −(Ea/R)(1/T_r − 1/T̄). The temperature reference is always chosen to zero ρ(r, Ea) — the
    plain mean T̄ only does that for k, not for a rate at another conversion. single: α_s = α_r,
    given (alpha_r) or the value minimising ρ(r,m)² + ρ(r,n)² (with c_E solved for each α_r).
    two: (c_m, c_n, c_E) solve Cov(ln r, ·) = 0 exactly — the regression of ln k on the others."""
    shape = [k for k in ("m", "n") if k in free]
    if "kref" not in free or not (mode == "k" and "Ea" in free
                                  or mode in ("single", "two") and shape):
        return None
    m, n, Ea = theta[2], theta[3], theta[1]
    ik = free.index("kref")
    iE = free.index("Ea") if "Ea" in free else None

    def to_ref(a, b, cE):
        T_r = Tbar_C
        if cE and iE is not None:
            inv = 1 / (Tbar_C + 273.15) - cE * R_GAS / Ea
            T_r = 1 / inv - 273.15 if inv > 0 else np.inf
        return (float(a), float(b), float(T_r))

    def cE_for(cm, cn):                                   # zero Cov(ln r, ln Ea)
        if iE is None:
            return 0.0
        cov = Sig[ik, iE]
        if "m" in free:
            cov += cm * Sig[free.index("m"), iE]
        if "n" in free:
            cov += cn * Sig[free.index("n"), iE]
        return -cov / Sig[iE, iE]

    def corr_with(cm, cn, cE):
        J = np.eye(len(free))
        if "m" in free:
            J[ik, free.index("m")] = cm
        if "n" in free:
            J[ik, free.index("n")] = cn
        if iE is not None:
            J[ik, iE] = cE
        return corr(J @ Sig @ J.T)

    if mode == "k":
        return to_ref(0.0, 0.0, cE_for(0.0, 0.0))
    if mode == "two":
        S = [free.index(k) for k in ("m", "n", "Ea") if k in free]
        c = dict(zip([free[j] for j in S],
                     -np.linalg.solve(Sig[np.ix_(S, S)], Sig[S, ik])))
        a = c["m"] / m if "m" in c else None
        b = c["n"] / n if "n" in c else None
        if a is None:                                     # m fixed: its reference is moot
            a = float(np.log(-np.expm1(b))) if b < 0 else 0.0
        if b is None:
            b = float(np.log(-np.expm1(a))) if a < 0 else 0.0
        return to_ref(a, b, c.get("Ea", 0.0))

    if alpha_r is not None:
        a, b = np.log(alpha_r), np.log1p(-alpha_r)
        return to_ref(a, b, cE_for(m * a, n * b))
    best = None
    for x in 1 / (1 + np.exp(-np.linspace(-8.0, 8.0, 641))):  # logit grid on (0, 1)
        a, b = np.log(x), np.log1p(-x)
        cE = cE_for(m * a, n * b)
        C = corr_with(m * a, n * b, cE)
        v = sum(C[ik, free.index(k)] ** 2 for k in shape)
        if best is None or v < best[0]:
            best = (v, a, b, cE)
    return to_ref(*best[1:])
