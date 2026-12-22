"""The sections of the single page, one module per tool; each exposes render(ctx), ctx being the
sidebar's Context, and ABOUT, its explanation.

  model.py         the model's equations, at the top of the page
  editor.py        Design tab: design library + interactive editor (the model's curves, runs on
                   top, extended to the prediction target)
  optimal.py       top of the Optimal & compare tab: D / A / c / decorrelation / c-by-simulation
                   exchange
  compare.py       Optimal & compare tab: the optimal design, then efficiency table and design maps
  correlations.py  below the tabs: correlations of the three estimators for the current design
  sensitivity.py   last: local sensitivity analysis of the trajectories (which parameter, where)
  common.py        helpers shared by the sections
"""
