"""Widget helpers.

Streamlit deletes the state of a widget that is not rendered in a run, so a value would reset when
its widget is hidden for a while (another model preset, the bounds of a slider, a parameter of
another initial-condition mode) and comes back. Widgets whose key starts with
PERSIST keep their value: keep_state() re-assigns them at the top of every run, and widgets are
created from session state (seed) instead of a `value=` argument.
"""

import streamlit as st

PERSIST = "p:"


def keep_state():
    """Carry every persistent widget value over to this run (call before any widget)."""
    ss = st.session_state
    for k in list(ss.keys()):
        if isinstance(k, str) and k.startswith(PERSIST):
            ss[k] = ss[k]


def seed(key, default):
    """Give `key` a value in session state unless it has one."""
    if key not in st.session_state:
        st.session_state[key] = default


def bounded_slider(spec, key, *, edit=False, label=None, help=None):
    """A slider (model.Slider spec) whose min/max the user can override. When `edit` is on, two
    number inputs for the bounds appear above it; the value is always clamped into the (possibly
    rescaled) range, so changing the bounds never raises."""
    ss = st.session_state
    cast = int if spec.is_int else float
    fmt = "%d" if spec.is_int else None
    label = label or spec.label
    lo, hi, step = cast(spec.lo), cast(spec.hi), cast(spec.step)
    seed(key + "__lo", lo)
    seed(key + "__hi", hi)
    if edit:
        c1, c2 = st.columns(2)
        c1.number_input(f"{label} min", step=step, format=fmt, key=key + "__lo")
        c2.number_input(f"{label} max", step=step, format=fmt, key=key + "__hi")
    lo, hi = cast(ss[key + "__lo"]), cast(ss[key + "__hi"])
    if hi <= lo:                                     # keep a valid, non-empty range
        hi = lo + step
    seed(key, cast(spec.default))
    ss[key] = cast(min(max(ss[key], lo), hi))
    return st.slider(label, lo, hi, step=step, format=fmt, help=help or spec.help, key=key)


def about(markdown, *, title="About"):
    """Collapsible explanation shown at the top of a section."""
    with st.expander(f"ℹ️ {title}"):
        st.markdown(markdown)
