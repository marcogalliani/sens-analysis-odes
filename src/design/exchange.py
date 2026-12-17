"""Exact optimal designs by point exchange (modified Fedorov, Cook & Nachtsheim 1980).

Port of `optimal_design` in docs/examples/opt_designs.R, extended with the constraints of the
dashboard: the candidates are (temperature, state node) pairs plus a single time-0 point, a design
has `budget` runs, at most `max_rep` replicates per candidate (0 = unlimited, as in the R example;
1 = at most one sample per node) and at most `max_temps` distinct temperatures. The time-0
candidate stands for every temperature arm and holds up to max_rep × max_temps runs.
"""

import numpy as np

from .criteria import criterion

T0 = -1          # temperature index of the time-0 candidate: its information is T-independent


def optimal_design(S, temps_C, model, *, crit="D", budget, max_temps, max_rep=0,
                   cand_nodes=None, g=None, n_starts=6, seed=0, max_passes=50, sim=None,
                   start=None, screen=8, sim_tol=1e-3, progress=None):
    """Best design found with `budget` runs, as a sorted list of (temperature index, node) with
    replicates repeated; the time-0 runs have temperature index T0.

    S: (nT, n_state, P) sensitivities (design_sensitivities); model: criteria.InfoModel; g: the
    prediction gradient, needed for crit = "c". Each start is improved by two moves until neither
    helps:
      * point exchange: move one run to the admissible candidate that most improves `crit`;
      * temperature swap: move all runs of one temperature to the same nodes of an unused
        candidate temperature (point exchange alone rarely changes WHICH temperatures are used
        once max_temps is reached).
    Starts: a D-greedy one (add the candidate that most increases log det of the slightly
    regularised information, the standard way to a non-singular start) plus n_starts − 1 random
    admissible designs (seeded, so the result is reproducible).

    crit = "csim" minimises the simulated prediction variance of `sim` (simulation.PredictionDraws,
    which needs g too). It is far costlier than the closed-form criteria, so it starts from one
    design only, `start` ((temperature index, node) as returned here) or else the delta-method
    c-optimal design, and screens every move with the delta method: of all admissible exchanges
    (or temperature swaps), only the `screen` best by gᵀM⁻¹g are simulated, together, in one
    batched integration; it stops after a pass that lowers the simulated SD by less than a relative
    sim_tol (the Monte Carlo accuracy of ~10³ draws). progress(fraction, text), if given, is
    called as the search advances."""
    nT, N, P = S.shape
    temps_C = np.asarray(temps_C, float)
    nodes = sorted(set(range(N) if cand_nodes is None else (int(i) for i in cand_nodes)))
    later = [i for i in nodes if i > 0]
    has_t0 = 0 in nodes
    cand_T = np.array(([T0] if has_t0 else []) + [ti for ti in range(nT) for _ in later], int)
    cand_i = np.array(([0] if has_t0 else []) + [i for _ in range(nT) for i in later], int)
    C = len(cand_T)
    index = {(int(t), int(i)): c for c, (t, i) in enumerate(zip(cand_T, cand_i))}
    flat = S[np.maximum(cand_T, 0), cand_i]
    outer = np.einsum("ci,cj->cij", flat, flat)
    T_of = np.where(cand_T >= 0, temps_C[np.maximum(cand_T, 0)], np.nan)

    max_temps = int(max(1, min(max_temps, nT)))
    rep = int(max_rep) if max_rep else int(budget)
    # replicate cap per candidate; time 0 is one candidate standing for every temperature arm, so it
    # may hold `rep` runs per arm (with max_rep = 1: one time-0 sample per temperature, as before)
    cap = np.full(C, rep)
    if has_t0 and max_rep:
        cap[0] = rep * max_temps
    budget = int(min(budget, (cap[0] if has_t0 else 0) + max_temps * len(later) * rep))
    delta = 1e-8 * float(np.median(np.einsum("cii->c", outer)) or 1.0)
    Ireg = delta * np.eye(len(model.free))

    def score(Ms, Tbars, crit_, reg=False):
        Mf, gf = model.transform(Ms, Tbars, g)
        return criterion(Mf + Ireg if reg else Mf, crit_, gf)

    def better(v, cur):
        return v < cur - (1e-10 * max(1.0, abs(cur)) if np.isfinite(cur) else 0.0)

    class Design:
        def __init__(self, cands=()):
            self.n = np.zeros(C, int)
            self.M = np.zeros((P, P))
            self.per_T = np.zeros(nT, int)               # runs after t = 0, per temperature
            for c in cands:
                self.add(c)

        def add(self, c, k=1):
            self.n[c] += k
            self.M += k * outer[c]
            if cand_T[c] >= 0:
                self.per_T[cand_T[c]] += k

        def remove(self, c, k=1):
            self.add(c, -k)

        def tbar(self):
            used = self.per_T > 0
            return temps_C[used].mean() if used.any() else model.T_base

        def admissible(self):
            """(ok, Tbar) over the candidates: whether one more run at c is admissible, and the
            mean temperature of the design with it."""
            in_use = self.per_T > 0
            n_used, s_used = int(in_use.sum()), temps_C[in_use].sum()
            new_T = (cand_T >= 0) & ~in_use[np.maximum(cand_T, 0)]
            Tbar = np.where(new_T, (s_used + T_of) / (n_used + 1),
                            s_used / n_used if n_used else model.T_base)
            return (self.n < cap) & (~new_T | (n_used < max_temps)), Tbar

        def candidates(self, crit_, reg=False):
            """Criterion of design + one run at c, for every admissible c (inf elsewhere)."""
            ok, Tbar = self.admissible()
            vals = np.full(C, np.inf)
            if ok.any():
                vals[ok] = score(self.M[None] + outer[ok], Tbar[ok], crit_, reg)
            return vals

        def value(self):
            if not self.n.any():
                return np.inf
            return float(score(self.M[None], [self.tbar()], crit)[0])

    def improve(d):
        cur = d.value()
        for _ in range(max_passes):
            improved = False
            for r in np.repeat(np.arange(C), d.n):               # point exchange, run by run
                if d.n[r] == 0:
                    continue
                d.remove(r)
                vals = d.candidates(crit)
                vals[r] = min(vals[r], cur)                      # putting r back is allowed
                c = int(np.argmin(vals))
                if c != r and better(vals[c], cur):
                    cur, improved = float(vals[c]), True
                else:
                    c = r
                d.add(c)
            best = (cur, None)                                   # temperature swap
            for u, free_T, nodes_u, k_u, Ms, Tbar in swaps(d):
                vals = score(Ms, Tbar, crit)
                j = int(np.argmin(vals))
                if better(vals[j], best[0]):
                    best = (float(vals[j]), (u, free_T[j], nodes_u, k_u))
            if best[1] is not None:
                swap(d, *best[1])
                cur, improved = d.value(), True
            if not improved:
                break
        return d, cur

    def swaps(d):
        """Every temperature swap of d: per used temperature u, (u, free temperatures, its nodes,
        their run counts, the information (V, P, P) and T̄ (V,) after moving u's runs to each
        free temperature)."""
        used = np.flatnonzero(d.per_T > 0)
        free_T = np.flatnonzero(d.per_T == 0)
        if not (len(free_T) and len(used)):
            return
        for u in used:
            cu = np.array([index[(int(u), i)] for i in later])
            k = d.n[cu]
            sel = k > 0
            nodes_u, k_u = np.array(later)[sel], k[sel]
            Mu = np.einsum("k,kij->ij", k_u, outer[cu[sel]])
            cv = np.array([[index[(int(v), int(i))] for i in nodes_u] for v in free_T])
            Mv = np.einsum("k,vkij->vij", k_u, outer[cv])
            Tbar = (temps_C[used].sum() - temps_C[u] + temps_C[free_T]) / len(used)
            yield u, free_T, nodes_u, k_u, d.M[None] - Mu + Mv, Tbar

    def swap(d, u, v, nodes_u, k_u):
        for i, k in zip(nodes_u, k_u):
            d.remove(index[(int(u), int(i))], int(k))
            d.add(index[(int(v), int(i))], int(k))

    def simulated(Ms, Tbars):
        Mf, _ = model.transform(Ms, Tbars)
        return sim.variance(Mf, model.jacobian(Tbars))

    def improve_sim(d):
        """improve() for crit = "csim": every move screened by the delta method, the `screen`
        best simulated in one batch."""
        cur = float(simulated(d.M[None], [d.tbar()])[0])
        n_runs = int(d.n.sum())
        for p in range(max_passes):
            improved, before = False, cur
            for j, r in enumerate(np.repeat(np.arange(C), d.n)):   # point exchange
                if progress and j % 4 == 0:
                    progress(j / n_runs, f"pass {p + 1}: run {j + 1}/{n_runs}, "
                                         f"simulated SD ŷ = {np.sqrt(cur):.4g}")
                if d.n[r] == 0:
                    continue
                d.remove(r)
                vals = d.candidates("c")
                vals[r] = np.inf                                 # r itself scores cur
                top = [c for c in np.argsort(vals)[:screen] if np.isfinite(vals[c])]
                c = r
                if top:
                    Tbar = d.admissible()[1][top]
                    sv = simulated(d.M[None] + outer[top], Tbar)
                    k = int(np.argmin(sv))
                    if better(sv[k], cur):
                        cur, c, improved = float(sv[k]), top[k], True
                d.add(c)
            if progress:
                progress(1.0, f"pass {p + 1}: temperature swaps, simulated SD ŷ = "
                              f"{np.sqrt(cur):.4g}")
            moves, Ms, Tbars, dv = [], [], [], []                  # temperature swap
            for u, free_T, nodes_u, k_u, Mn, Tbar in swaps(d):
                v = score(Mn, Tbar, "c")
                for j in range(len(free_T)):
                    moves.append((u, free_T[j], nodes_u, k_u))
                    Ms.append(Mn[j]); Tbars.append(Tbar[j]); dv.append(v[j])
            top = [i for i in np.argsort(dv)[:screen] if np.isfinite(dv[i])]
            if top:
                sv = simulated(np.array([Ms[i] for i in top]), np.array([Tbars[i] for i in top]))
                k = int(np.argmin(sv))
                if better(sv[k], cur):
                    swap(d, *moves[top[k]])
                    cur, improved = float(sv[k]), True
            if not improved or cur > before * (1 - sim_tol) ** 2:   # SD gained < sim_tol
                break
        return d, cur

    if crit == "csim":
        if sim is None or g is None:
            raise ValueError('crit = "csim" needs sim and g')
        if start is None:
            start = optimal_design(S, temps_C, model, crit="c", budget=budget,
                                   max_temps=max_temps, max_rep=max_rep, cand_nodes=cand_nodes,
                                   g=g, n_starts=n_starts, seed=seed, max_passes=max_passes)
        d0 = Design([index[(int(t), int(i))] for t, i in start])
        Mf, _ = model.transform(d0.M[None], [d0.tbar()])
        sim.calibrate(Mf, model.jacobian([d0.tbar()]))
        d, _ = improve_sim(d0)
        return sorted((int(cand_T[c]), int(cand_i[c])) for c in np.flatnonzero(d.n)
                      for _ in range(d.n[c]))

    starts = []
    greedy = Design()
    for _ in range(budget):
        vals = greedy.candidates("D", reg=True)
        c = int(np.argmin(vals))
        if not np.isfinite(vals[c]):
            break
        greedy.add(c)
    starts.append(greedy)
    rng = np.random.default_rng(seed)
    for _ in range(max(0, n_starts - 1)):
        Ts = set(rng.choice(nT, max_temps, replace=False).tolist())
        allowed = np.flatnonzero([(t == T0) or (t in Ts) for t in cand_T])
        pool = np.repeat(allowed, cap[allowed])
        pick = rng.choice(len(pool), min(budget, len(pool)), replace=False)
        starts.append(Design(pool[pick]))

    best_d, best_v = None, np.inf
    for d in starts:
        d, v = improve(d)
        if best_d is None or v < best_v:
            best_d, best_v = d, v
    return sorted((int(cand_T[c]), int(cand_i[c])) for c in np.flatnonzero(best_d.n)
                  for _ in range(best_d.n[c]))


def to_runs(design, temps_C):
    """(T [°C], node) runs of an optimal_design result. Time-0 runs go to the coldest temperature
    of the design (the candidate list's coldest if the design has none), as in the R example."""
    used = sorted({float(temps_C[ti]) for ti, _ in design if ti != T0})
    T0_temp = used[0] if used else float(min(temps_C))
    return tuple(sorted((round(T0_temp if ti == T0 else float(temps_C[ti]), 1), int(i))
                        for ti, i in design))


def from_runs(runs, temps_C):
    """Inverse of to_runs: (temperature index into temps_C, node) of runs (T [°C], node), with the
    time-0 runs on the shared time-0 candidate T0."""
    index = {round(float(T), 1): j for j, T in enumerate(temps_C)}
    return [(T0, 0) if int(i) == 0 else (index[round(float(T), 1)], int(i)) for T, i in runs]
