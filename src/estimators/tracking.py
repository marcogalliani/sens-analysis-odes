"""The two tracking estimators: generalized profiling and the penalized outer objective.

Both smooth the data with the same inner problem on the state grid,

    J(x, θ) = SSE(x, θ) + λ·PEN(x, θ),    SSE = ½‖z(x, θ) − Y‖²,    PEN = ½‖r(x, θ)‖²,

with predicted data z(x, θ) = O_T(a(θ) + c(θ)·x) per temperature and the one-step (shooting)
residual of the same RK4 map the NLS solver integrates,

    r_0 = x_0 − x0(θ),    r_i = x_i − Φ(x_{i−1}; θ).

They differ in the OUTER objective:

  profiling  H(θ)  = SSE(x_θ, θ)       Σ₃ = (ZᵀZ)⁻¹ [σ² A Aᵀ] (ZᵀZ)⁻¹
  penalized  H̃(θ) = J(x_θ, θ)          Σ₂ = B⁻¹ M B⁻¹ (envelope theorem)

Both are M-estimators (x_θ depends on the data), so their covariance is a sandwich; both converge
to the NLS covariance as λ → ∞, where the inner problem is forced onto the ODE manifold.

Two properties the implementation satisfies, for each parameterisation:
  * λ → ∞: all three estimators coincide — the sharpest test of the code (see blocks()).
  * Reparametrisation consistency: Σ_alpha(λ·(C0−L0)²) = J Σ_y(λ) Jᵀ, J = ∂ln θ_alpha/∂ln θ_y. The
    penalty in y is (C0−L0)² times the penalty in α, so λ in the y-model is λ·(C0−L0)² in the
    α-model.
"""

import numpy as np

from ..grid import obs_operators
from ..model.solve import flow_map, trajectory
from ..numerics import log_fd, safe_inv


def blocks(par, theta, temps_C, Tref_C, grid, obs, keys):
    """Per-temperature (R, G, E_x, E_θ) shared by both sandwiches.

    R = ∂r/∂x is unit-diagonal with −∂Φ/∂x on the subdiagonal; G = ∂r/∂θ has first row −∂x0/∂θ.
    E_x = ∂e/∂x = c·O and E_θ = ∂e/∂θ = O(∂a/∂θ + x ∂c/∂θ), with e = z(x, θ) − Y. Building the
    penalty from the solver's own flow map, and anchoring the initial condition, are both
    load-bearing: they make −R⁻¹G reproduce the NLS state sensitivity, hence make all three
    estimators agree as λ → ∞. A plain Dx − f(x, θ) collocation residual has no initial condition,
    so its R inherits the kernel of the variational operator and is near-singular."""
    theta = np.asarray(theta, float)
    cols = [par.pkeys.index(k) for k in keys]
    T_K = np.asarray(temps_C, float) + 273.15
    t_fine, idx = grid.fine()
    Tref = float(Tref_C) + 273.15
    n_state = grid.n_state
    Os = obs_operators(n_state, obs, len(T_K))

    dt_fine = t_fine[1] - t_fine[0]
    I_N = np.eye(n_state)
    i = np.arange(1, n_state)

    eps = par.fd_eps(theta, par.x0(theta))
    # ∂x0/∂θ: with a free IC, nonzero for the IC parameter only. With a fixed-ε IC it is nonzero
    # wherever x0 depends on θ — e.g. y0 = C0 − ε loads ∂y0/∂C0 = 1 onto C0's column.
    dx0dth = log_fd(par.x0, theta, cols, eps)
    _, c = par.obs(theta)
    dadth = log_fd(lambda th: par.obs(th)[0], theta, cols, eps)
    dcdth = log_fd(lambda th: par.obs(th)[1], theta, cols, eps)

    out = []
    for Tk, O in zip(T_K, Os):
        x = trajectory(par, theta, Tk, t_fine, idx, Tref)
        xp = x[:-1]                                  # x_{i−1}, the point each step starts from

        # ∂Φ/∂x — Φ acts elementwise, so the state Jacobian of the step is diagonal. The step is
        # capped at 1e-3 × the distance to the nearest root, so an IC ε from the root is resolved.
        # A state AT the completion root (n < 1 reaches it in finite time) is held there by the
        # integrator's clamp, so Φ is defined on both sides and the base step is used.
        hx = np.minimum(1e-6 * par.xscale(theta), 1e-3 * par.dist(xp, theta))
        hx = np.where(hx > 0, hx, 1e-6 * par.xscale(theta))
        dphidx = (flow_map(par, xp + hx, theta, Tk, dt_fine, Tref, grid.refine)
                  - flow_map(par, xp - hx, theta, Tk, dt_fine, Tref, grid.refine)) / (2 * hx)

        # ∂Φ/∂θ in log-parameters, matching the NLS sensitivities
        dphidth = log_fd(lambda th: flow_map(par, xp, th, Tk, dt_fine, Tref, grid.refine),
                         theta, cols, eps)

        R = I_N.copy()                               # row 0 is e_0ᵀ: ∂r_0/∂x = e_0
        R[i, i - 1] = -dphidx
        G = np.zeros((n_state, len(cols)))
        G[0, :] = -dx0dth                            # ∂r_0/∂θ = −∂x0/∂θ
        G[i, :] = -dphidth

        Ex = c * O                                   # ∂e/∂x
        Eth = O @ (np.ones((n_state, 1)) * dadth + np.outer(x, dcdth))   # ∂e/∂θ
        out.append((R, G, Ex, Eth))
    return out


def penalized_bm(par, theta, temps_C, Tref_C, grid, obs, keys, lam, blk=None):
    """(B, M) of Σ₂ = B⁻¹ M B⁻¹ with Gauss–Newton Hessian blocks of J(x, θ).

    Blocks are assembled at the true θ and its exact trajectory x_θ, where r = 0 and e = 0 to
    machine precision, so residual-weighted second derivatives drop and Gauss–Newton is exact:

        J_xx = E_xᵀE_x + λRᵀR,   J_xθ = E_xᵀE_θ + λRᵀG,   J_θθ = E_θᵀE_θ + λGᵀG

    Envelope theorem: the score is g = ∂J/∂θ at x̂(θ) = E_θᵀe + λGᵀr, and x̂ responds to the data
    through dx̂/dY = J_xx⁻¹E_xᵀ, so

        B = J_θθ − J_θx J_xx⁻¹ J_xθ,      A = dg/dY = −E_θᵀ + J_θx J_xx⁻¹ E_xᵀ,      M = A Aᵀ

    As λ → ∞, x̂ → x*(θ) and H̃(θ) → SSE(x*(θ), θ), the NLS objective, so Σ₂ → Σ₀ however sparse the
    data are. `blk`: the blocks() of the same arguments, if already computed."""
    P = len(keys)
    B = np.zeros((P, P))
    M = np.zeros((P, P))
    for R, G, Ex, Eth in blk or blocks(par, theta, temps_C, Tref_C, grid, obs, keys):
        Jxx = Ex.T @ Ex + lam * (R.T @ R)
        Jxth = Ex.T @ Eth + lam * (R.T @ G)
        Jthth = Eth.T @ Eth + lam * (G.T @ G)
        W = np.linalg.solve(Jxx, Jxth)               # J_xx⁻¹ J_xθ  (= −dx̂/dθ)
        A = -Eth.T + W.T @ Ex.T                      # dg/dY  (J_xx symmetric)
        B += Jthth - Jxth.T @ W
        M += A @ A.T                                 # σ² factored out
    return B, M


def profiling_bm(par, theta, temps_C, Tref_C, grid, obs, keys, lam, blk=None):
    """(Bread, Meat) of Σ₃ = (ZᵀZ)⁻¹ [σ² A Aᵀ] (ZᵀZ)⁻¹, the sandwich for H(θ) = SSE(x_θ, θ).

    The outer objective is the plain data fit of the *smoothed* trajectory, so the penalty acts only
    through x_θ. Because x_θ depends on the data (dx_θ/dY = J_xx⁻¹E_xᵀ ≠ 0), this is an M-estimator,
    NOT an NLS problem: the naive NLS formula is wrong at finite λ and only right as λ → ∞. With the
    total sensitivity of the fitted data

        Z = dz(x_θ, θ)/dθ = E_θ + E_x X,    X = dx_θ/dθ = −J_xx⁻¹ J_xθ

    the score is g = Zᵀe, the bread is ZᵀZ and dg/dY = A = Zᵀ(E_x J_xx⁻¹ E_xᵀ − I_obs).

    As λ → 0 the smoother interpolates the data for ANY θ, so θ falls out of the outer objective at
    leading order: profiling loses identification exactly where the penalized estimator, which
    keeps λ·PEN in the outer objective, retains it. Σ₀ ⪯ Σ₂ ⪯ Σ₃ in the Loewner order for λ ≳ 0.1.
    `blk`: the blocks() of the same arguments, if already computed."""
    P = len(keys)
    Bread = np.zeros((P, P))
    Meat = np.zeros((P, P))
    for R, G, Ex, Eth in blk or blocks(par, theta, temps_C, Tref_C, grid, obs, keys):
        I_obs = np.eye(Ex.shape[0])
        Jxx_inv = safe_inv(Ex.T @ Ex + lam * (R.T @ R))
        X = -Jxx_inv @ (Ex.T @ Eth + lam * (R.T @ G))     # dx_θ/dθ = −J_xx⁻¹ J_xθ
        Z = Eth + Ex @ X                                  # dz/dθ, total
        A = Z.T @ (Ex @ Jxx_inv @ Ex.T - I_obs)           # dg/dY
        Bread += Z.T @ Z
        Meat += A @ A.T                                   # σ² factored out
    return Bread, Meat
