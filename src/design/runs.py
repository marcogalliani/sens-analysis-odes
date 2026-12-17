"""Experimental designs as multisets of runs.

A design is stored by the dashboard as a SCHEDULE: the included temperatures and, for each, its
sampling times (a time may repeat: replicates). For computing it is a tuple of RUNS (T [°C], state
node), sorted, with repetitions. Times snap to the nearest node of the current state grid, so a
schedule survives a change of grid resolution.

The time-0 measurement is special: the initial condition does not depend on temperature, so a run
at t = 0 carries the same NLS information at any temperature. It does not count as a temperature of
the design (for T̄ and for the max-temperatures constraint of the optimiser).
"""

import numpy as np

from ..grid import uniform_nodes


def tkey(T):
    """Canonical temperature key (0.1 °C resolution)."""
    return round(float(T), 1)


def runs_from_schedule(temps_on, samples, grid):
    """((T, node), …) for the included temperatures, sorted, replicates repeated."""
    return tuple(sorted((tkey(T), i) for T in temps_on for i in grid.snap(samples.get(T, []))))


def schedule_from_runs(runs, grid):
    """{T: sampling times} of a tuple of runs."""
    out = {}
    for T, i in sorted(runs):
        out.setdefault(tkey(T), []).extend(grid.node_times([i]))
    return out


def per_temperature(runs):
    """(temperatures with runs, one tuple of nodes per temperature) — the `obs` argument of the
    estimators."""
    temps = sorted({T for T, _ in runs})
    return tuple(temps), tuple(tuple(sorted(i for T2, i in runs if T2 == T)) for T in temps)


def data_temps(runs):
    """Temperatures with at least one run after t = 0."""
    return sorted({T for T, i in runs if i > 0})


def mean_temperature(runs, default):
    """T̄: mean of the data temperatures (see data_temps), `default` if there are none."""
    temps = data_temps(runs)
    return float(np.mean(temps)) if temps else float(default)


def uniform_times(n, grid):
    """n sampling times spread uniformly over the state grid."""
    return grid.node_times(uniform_nodes(grid.n_state, n))


def factorial(temps, times):
    """Schedule sampling every temperature at every time (a full factorial design)."""
    return {tkey(T): sorted(float(t) for t in times) for T in temps}


def describe(runs, grid, unit=""):
    """Rows (T, number of runs, sampling times with replicate counts) for a table."""
    rows = []
    for T in sorted({T for T, _ in runs}):
        nodes = [i for T2, i in runs if T2 == T]
        cells = []
        for i in sorted(set(nodes)):
            t = grid.node_times([i])[0]
            k = nodes.count(i)
            cells.append(f"{t:.3g}" + (f" ×{k}" if k > 1 else ""))
        rows.append({"T [°C]": T, "runs": len(nodes),
                     f"sampling times{f' [{unit}]' if unit else ''}": ", ".join(cells)})
    return rows
