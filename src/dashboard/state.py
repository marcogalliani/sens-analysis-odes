"""The experimental design held in session state, and every way to edit it.

Per model preset the app keeps
  designs[preset]    the CURRENT design, edited in the editor:
                       pool     every temperature the editor knows [°C], included or not
                       on       the included ones
                       samples  {T: sampling times}, a time repeated k times = k replicates; kept
                                for excluded temperatures too
                       undo     the design before the last load/apply (one level); a load
                                replaces the pool by the loaded design's temperatures
  libraries[preset]  named designs {name: {"samples": {T: times}, "kind", "sig"}}: the preset's
                     benchmarks, computed optimal designs and designs saved by the user.

Sampling times are stored as times and snapped to the CURRENT state grid when used, so a design
survives a change of grid resolution. All edits go through callbacks, which Streamlit runs before
the script, so every widget is built from the already-updated state. Callbacks read the grid from
the mirror the app writes at the end of each run (mirror()).
"""

import streamlit as st

from ..design import factorial, runs_from_schedule, tkey, uniform_times
from ..grid import TimeGrid
from ..model import PRESETS


def _ss():
    return st.session_state


def preset():
    return PRESETS[_ss().get("p:preset", next(iter(PRESETS)))]


def init(preset_, grid):
    """Create the current design and the library of `preset_` on first use."""
    ss = _ss()
    if "designs" not in ss:
        ss.designs, ss.libraries = {}, {}
    if preset_.key in ss.designs:
        return
    lib = {name: {"samples": factorial(temps, times), "kind": "benchmark", "sig": None}
           for name, (temps, times) in preset_.benchmarks.items()}
    ss.libraries[preset_.key] = lib
    samples = {T: uniform_times(preset_.n_samples, grid) for T in preset_.temps}
    on = list(preset_.temps_on)
    if preset_.initial_design:
        start = lib[preset_.initial_design]["samples"]
        samples.update({T: list(t) for T, t in start.items()})
        on = sorted(start)
    ss.designs[preset_.key] = {"pool": sorted(set(preset_.temps) | set(on)), "on": on,
                               "samples": samples, "undo": None}


def store():
    return _ss().designs[preset().key]


def library():
    return _ss().libraries[preset().key]


def mirror(grid):
    """Remember the grid of this run for the callbacks of the next one."""
    _ss()["_grid"] = (grid.t_h, grid.n_state, grid.refine)


def grid():
    g = _ss().get("_grid")
    if g is None:
        p = preset()
        return TimeGrid(p.t_h, int(p.n_state.default), p.refine)
    return TimeGrid(*g)


def n_default():
    """Samples per temperature of a uniform schedule, until the editor's own box says otherwise."""
    return int(preset().n_samples)


def current_schedule():
    """{T: times} of the included temperatures."""
    d = store()
    return {T: list(d["samples"].get(T, [])) for T in sorted(d["on"])}


def runs(schedule, grid_):
    return runs_from_schedule(sorted(schedule), schedule, grid_)


def _snapshot():
    d = store()
    return {"pool": list(d["pool"]), "on": list(d["on"]),
            "samples": {T: list(v) for T, v in d["samples"].items()}}


# ── callbacks ─────────────────────────────────────────────────────────────────────────────────
def add_temperature(T, n=None):
    """Add T to the pool, with n uniform samples (default n_default()), and include it."""
    d, T = store(), tkey(T)
    if T not in d["pool"]:
        d["pool"] = sorted(d["pool"] + [T])
        d["samples"][T] = uniform_times(max(1, int(n or n_default())), grid())
    if T not in d["on"]:
        d["on"] = sorted(d["on"] + [T])


def load_design(schedule):
    """Make `schedule` ({T: times}) the current design; the previous one stays undoable. The
    temperatures of the previous design that `schedule` does not use are dropped, not kept as
    excluded ones (undo brings them back)."""
    d = store()
    d["undo"] = _snapshot()
    on = sorted(tkey(T) for T in schedule)
    d["pool"] = list(on)
    d["on"] = list(on)
    d["samples"] = {tkey(T): sorted(float(t) for t in times) for T, times in schedule.items()}


def load_named(name):
    if name in library():
        load_design(library()[name]["samples"])


def undo():
    d = store()
    u = d.get("undo")
    if u:
        d.update(pool=u["pool"], on=u["on"], samples=u["samples"], undo=None)


def save_current(name, kind="saved", sig=None):
    name = (name or "").strip()
    if name:
        library()[name] = {"samples": current_schedule(), "kind": kind, "sig": sig}


def save_schedule(name, schedule, kind, sig=None):
    library()[name] = {"samples": schedule, "kind": kind, "sig": sig}


def delete_named(name):
    library().pop(name, None)


def on_editor_edit():
    apply_design_edit(_ss()["design_editor"].get("edit"))


def apply_design_edit(ev):
    """Apply one edit sent by the design editor. Payloads (see editor.js):
         toggle_temp {T}          include / exclude a temperature
         add_temp {T, n}          add a temperature (n uniform samples) and include it
         delete_temp {T}          drop a temperature from the pool
         toggle_sample {T, i}     no run at node i → one run; otherwise remove all its runs
         add_run {T, i}           one more replicate at node i
         remove_run {T, i}        one replicate less at node i
         range {Ts, i0, i1, mode} "add": one run at each node of i0..i1 that has none;
                                  "remove": no runs at i0..i1 — for every T in Ts
         uniform {Ts, n}          n uniformly spread samples for every T in Ts
         clear {Ts}               empty schedule for every T in Ts
         copy {T}                 copy T's schedule to every included temperature"""
    if not isinstance(ev, dict):
        return
    d, g = store(), grid()
    op = ev.get("op")
    Ts = [tkey(T) for T in ev.get("Ts", []) if tkey(T) in d["pool"]]
    T = tkey(ev["T"]) if "T" in ev else None
    node = lambda t: g.snap([t])[0]
    samples = d["samples"]

    if op == "add_temp":
        add_temperature(T, ev.get("n"))
    elif T is not None and T not in d["pool"]:
        return                                             # stale event for a deleted temperature
    elif op == "toggle_temp":
        d["on"] = sorted(set(d["on"]) ^ {T})
    elif op == "delete_temp":
        d["pool"] = [x for x in d["pool"] if x != T]
        d["on"] = [x for x in d["on"] if x != T]
        samples.pop(T, None)
    elif op in ("toggle_sample", "add_run", "remove_run"):
        i, cur = int(ev["i"]), samples.get(T, [])
        hit = [t for t in cur if node(t) == i]
        if op == "add_run" or (op == "toggle_sample" and not hit):
            cur = cur + g.node_times([i])
        elif op == "toggle_sample":
            cur = [t for t in cur if node(t) != i]
        elif hit:
            cur = list(cur)
            cur.remove(hit[-1])
        samples[T] = sorted(cur)
    elif op == "range":
        lo, hi = sorted((int(ev["i0"]), int(ev["i1"])))
        for T_ in Ts:
            cur = samples.get(T_, [])
            if ev.get("mode") == "add":
                have = {node(t) for t in cur}
                cur = cur + g.node_times(i for i in range(lo, hi + 1) if i not in have)
            else:
                cur = [t for t in cur if not lo <= node(t) <= hi]
            samples[T_] = sorted(cur)
    elif op == "uniform":
        for T_ in Ts:
            samples[T_] = uniform_times(max(1, int(ev["n"])), g)
    elif op == "clear":
        for T_ in Ts:
            samples[T_] = []
    elif op == "copy":
        for T_ in d["on"]:
            samples[T_] = list(samples.get(T, []))
