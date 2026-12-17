"""The sections of the single page, one module per tool; each exposes render(ctx), ctx being the
sidebar's Context, and ABOUT, its explanation.

  model.py         the model's equations, at the top of the page
  editor.py        Edit tab: design library + interactive editor (the model's curves, runs on top)
  optimal.py       Optimal design tab: D / A / c / decorrelation exchange algorithm
  compare.py       Compare designs tab: efficiency table and design maps
  shelf_life.py    Shelf life tab: curves beyond the study, storage prediction
  correlations.py  below the tabs: correlations of the three estimators for the current design
  sensitivity.py   last: local sensitivity analysis of the trajectories (which parameter, where)
  common.py        helpers shared by the sections
"""
