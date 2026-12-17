"""Helpers shared by the sections of the page."""

import pandas as pd
import streamlit as st

from ...design import efficiency_table, mean_temperature
from .. import cache, state


def current_design(ctx):
    """(runs, T̄) of the current design: its runs ((T, node), …) and the mean temperature of the
    temperatures with data after t = 0, where the estimation centres k_ref."""
    runs = state.runs(state.current_schedule(), ctx.grid)
    return runs, mean_temperature(runs, ctx.T_star)


def signature(ctx, crit=None):
    """Everything an optimal design depends on besides the candidate set: used to flag designs
    computed at another operating point. The design by simulation also depends on σ and on the
    draws."""
    sig = (ctx.model_args, ctx.grid_args, tuple(ctx.free), ctx.rate_mode, ctx.alpha_r,
           ctx.t_pred, ctx.T_pred)
    return sig + (ctx.sigma, ctx.n_draws) if crit == "csim" else sig


def theme():
    """"dark" or "light": the theme the browser reports, which is unknown on the first run of a
    session, so then the configured base theme (light when none is configured)."""
    kind = st.context.theme.type or st.get_option("theme.base")
    return "dark" if kind == "dark" else "light"


def map_rows(designs, grid):
    """Long table of {name: runs} for plots.design_map: one row per distinct (T, t), with its
    number of replicates."""
    rows = []
    for name, runs in designs.items():
        for (T, i) in sorted(set(runs)):
            rows.append({"design": name, "T": T, "t": grid.node_times([i])[0],
                         "runs": runs.count((T, i))})
    return rows


def efficiency_df(ctx, designs, Tbar):
    """(DataFrame, column_config) of the efficiency table of {name: runs}."""
    metrics = cache.evaluate_designs(ctx, designs, Tbar)
    rows = efficiency_table(metrics, len(ctx.free), sigma=ctx.sigma)
    fmt = {c: st.column_config.NumberColumn(format="%.3f")
           for c in ("D-eff", "A-eff", "c-eff", "max |ρ|", "rms ρ")}
    fmt["SD prediction"] = st.column_config.NumberColumn(format="%.4g")
    return pd.DataFrame(rows), fmt
