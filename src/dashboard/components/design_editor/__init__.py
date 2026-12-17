"""Interactive design editor: a bidirectional Streamlit component (st.components.v2).

The plot shows the degradation curve of every temperature in the pool and the sampling schedule on
top. Every user action is sent back as one `edit` trigger, applied by state.apply_design_edit in a
callback (so every widget of the next run already sees the updated design).
"""

from pathlib import Path

import numpy as np
import streamlit as st

_HERE = Path(__file__).parent
_CSS = (_HERE / "editor.css").read_text()
_JS = (_HERE / "editor.js").read_text()


def _component():
    # registered on every run (cheap): the registry is per script run, not per import
    return st.components.v2.component("sb_design_editor", html='<div class="sp-root"></div>',
                                      css=_CSS, js=_JS)


def payload(t, curves, y_nodes, *, pool, on, nodes, grid, C0, L0, kinetics, n_default,
            unit="", storage=None, pred=None):
    """JSON payload of the editor. t: plotting times on [0, t_end], t_end ≥ t_h (the study window
    and, beyond it, its extension to the prediction time); curves: y on t per pool temperature;
    y_nodes: y on the state nodes; nodes: {T: sorted state nodes, replicates repeated}; kinetics:
    a short text on the rate, for the footer; storage: (T, y on t) of the storage temperature
    when it is not an included curve; pred: (t_pred, T_pred, ŷ), the prediction target. The
    curves are thinned to ≤ ~600 points for transport, keeping t_h."""
    t = np.asarray(t, float)
    step = max(1, (len(t) - 1) // 600)
    keep = np.unique(np.r_[np.arange(0, len(t), step), np.searchsorted(t, grid.t_h), len(t) - 1])
    keep = keep[keep < len(t)]
    r = lambda a: np.round(np.asarray(a, float), 6).tolist()
    return {
        "t_h": grid.t_h, "t_end": float(t[-1]), "n_state": grid.n_state, "t": r(t[keep]),
        "t_nodes": r(grid.t_nodes), "unit": unit,
        "curves": [{"T": T, "on": T in on, "y": r(curves[k][keep]), "yn": r(y_nodes[k]),
                    "sel": list(nodes.get(T, []))}
                   for k, T in enumerate(pool)],
        "storage": None if storage is None else {"T": storage[0], "y": r(storage[1][keep])},
        "pred": None if pred is None else dict(zip(("t", "T", "y"), map(float, pred))),
        "C0": C0, "L0": L0, "kinetics": kinetics, "n_default": n_default,
    }


def design_editor(data, *, key, on_edit):
    """Render the editor; on_edit is called (as a callback) after each user edit."""
    return _component()(key=key, data=data, on_edit_change=on_edit)
