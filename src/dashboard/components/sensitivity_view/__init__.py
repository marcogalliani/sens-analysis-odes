"""Sensitivity view: the current design on top, one sensitivity measure of one parameter below
(a Streamlit st.components.v2 component, display only).

The top panel repeats the design editor's picture (measured y per included temperature, the runs on
the curves) on the time window of the analysis; the bottom panel shares its time axis. A vertical
slider picks the parameter and a horizontal one the measure, from the sensitivity function to the
percentage influence. Every (measure, parameter) curve is sent at once, so both sliders and the
hover act in the browser, without a rerun; their positions survive reruns.
"""

from pathlib import Path

import numpy as np
import streamlit as st

_HERE = Path(__file__).parent
_CSS = (_HERE / "view.css").read_text()
_JS = (_HERE / "view.js").read_text()


def _component():
    # registered on every run (cheap): the registry is per script run, not per import
    return st.components.v2.component("sb_sensitivity_view", html='<div class="sv-root"></div>',
                                      css=_CSS, js=_JS)


def num(a, digits=5):
    """JSON-ready nested lists, `digits` significant digits, NaN/inf → None (a gap in a line)."""
    a = np.asarray(a, float)
    ok = np.isfinite(a) & (a != 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = 10.0 ** (digits - 1 - np.floor(np.log10(np.abs(np.where(ok, a, 1.0)))))
    r = np.where(ok, np.round(a * scale) / scale, a)
    return np.where(np.isfinite(r), r, None).tolist()


def sensitivity_view(data, *, key):
    """Render the view; data as built by sections/sensitivity.py (_payload)."""
    return _component()(key=key, data=data)
