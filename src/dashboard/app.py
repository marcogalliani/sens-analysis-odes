"""Streamlit app: a single page.

The sidebar sets the model and its operating point. The main area shows the model's equations,
the experimental design (tabs: design, with the editor and the prediction target; optimal &
compare, with the optimal design above the comparison of designs) and, below it,
the parameter correlations of the current design, recomputed after every edit, and the local
sensitivity analysis of the trajectories (which parameter matters, and where).
"""

import streamlit as st

from . import sidebar, state
from .sections import compare, correlations, editor, model, optimal, sensitivity
from .widgets import about, keep_state

DESIGN_TABS = (
    # section, tab label: the second tab renders the optimal design above the comparison
    (editor, "Design"),
    (compare, "Optimal & compare designs"),
)

DESIGN_ABOUT = """
A **design** is the set of runs of the stability study: which temperatures are stored and when
each is sampled, with replicates allowed. The editor shows the model's degradation curves with the
runs on top; the correlations below are always those of the current design. Everything is
*local*: evaluated at the parameters of the sidebar, which are unknown in practice.
"""


def main():
    st.set_page_config(page_title="Accelerated stability toolkit", layout="wide")
    keep_state()
    with st.sidebar:
        st.markdown("### Accelerated stability toolkit")
    ctx = sidebar.render()
    state.init(ctx.preset, ctx.grid)
    state.mirror(ctx.grid)
    sidebar.show_references(ctx)

    st.subheader("Model equations")
    model.render(ctx)
    if ctx.error:
        st.warning(ctx.error)
        return

    st.subheader("Experimental design")
    about("\n\n".join([DESIGN_ABOUT] + [s.ABOUT for s in (editor, optimal, compare)]),
          title="About the design tools")
    for tab, (section, _) in zip(st.tabs([label for _, label in DESIGN_TABS]), DESIGN_TABS):
        with tab:
            section.render(ctx)

    st.subheader("Parameter correlations of the current design")
    about(correlations.ABOUT, title="About the estimators")
    correlations.render(ctx)

    st.subheader("Local sensitivity analysis")
    about(sensitivity.ABOUT, title="About the sensitivity analysis")
    sensitivity.render(ctx)
