"""Time discretisation and observation operators.

Every experiment runs on [0, t_h]. The state trajectory x lives on a uniform STATE grid of
``n_state`` nodes (the grid the tracking penalty is built on); the ODE itself is integrated on a
``refine``-times finer grid so that the one-interval flow map Φ is accurate (RK4 error shows in the
correlations: fast kinetics on a coarse grid need more substeps). Data can only be taken at
state nodes: a design is a multiset of (temperature, node) pairs, and the observation operator O_T
of temperature T selects its observed nodes, with one row per run, so replicates are repeated rows.
"""

from dataclasses import dataclass

import numpy as np

from .numerics import REFINE


@dataclass(frozen=True)
class TimeGrid:
    t_h: float          # duration of every experiment
    n_state: int        # state nodes per temperature, endpoints included
    refine: int = REFINE    # RK4 substeps per state interval

    @property
    def t_nodes(self):
        return np.linspace(0.0, self.t_h, self.n_state)

    @property
    def dt(self):
        return self.t_h / (self.n_state - 1)

    def fine(self):
        """(t_fine, idx): the refined integration grid and the indices of the state nodes in it."""
        n_fine = (self.n_state - 1) * self.refine + 1
        return np.linspace(0.0, self.t_h, n_fine), np.arange(0, n_fine, self.refine)

    def node_times(self, nodes):
        return [round(int(i) * self.t_h / (self.n_state - 1), 9) for i in nodes]

    def snap(self, times):
        """State-node index nearest to each time, sorted. Repetitions are kept: two sampling
        times that snap to the same node are two runs (replicates) at that node."""
        hi = self.n_state - 1
        return sorted(min(max(int(round(t / self.t_h * hi)), 0), hi) for t in times)


def uniform_nodes(n_state, n_obs):
    """n_obs state-node indices spread uniformly across the grid, endpoints included (clamped to
    n_state; rounding can merge nodes, so fewer may come back)."""
    n_obs = min(int(n_obs), int(n_state))
    return np.unique(np.linspace(0, n_state - 1, n_obs).round().astype(int))


def selection(nodes, n_state):
    """O (len(nodes) × n_state): one row per run, selecting its state node. Repeated nodes give
    repeated rows, i.e. replicate measurements with independent noise."""
    nodes = np.sort(np.clip(np.asarray(nodes, int).ravel(), 0, n_state - 1))
    O = np.zeros((len(nodes), n_state))
    O[np.arange(len(nodes)), nodes] = 1.0
    return O


def obs_operators(n_state, obs, n_temps):
    """One observation operator per temperature.

    obs is either an int (the same n_obs uniform nodes at every temperature) or a sequence with one
    entry per temperature, each a collection of observed state-node indices (with repetitions for
    replicates). An entry may be empty: that temperature then carries no data and only the penalty
    sees it (its contribution to every estimator is 0)."""
    if np.isscalar(obs):
        return [selection(uniform_nodes(n_state, obs), n_state)] * n_temps
    if len(obs) != n_temps:
        raise ValueError(f"obs has {len(obs)} sampling schedules for {n_temps} temperatures")
    return [selection(nodes, n_state) for nodes in obs]
