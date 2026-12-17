"""The sections of the single page, one module per tool; each exposes render(ctx), ctx being the
sidebar's Context, and ABOUT, its explanation.

  model.py         the model's equations, at the top of the page
  editor.py        Design tab: design library + interactive editor (the model's curves, runs on
                   top, extended to the prediction target), then the optimal design below
  optimal.py       below the editor: D / A / c / decorrelation / c-by-simulation exchange
  compare.py       Compare designs tab: efficiency table and design maps
  correlations.py  below the tabs: correlations of the three estimators for the current design
  sensitivity.py   last: local sensitivity analysis of the trajectories (which parameter, where)
  common.py        helpers shared by the sections
"""
