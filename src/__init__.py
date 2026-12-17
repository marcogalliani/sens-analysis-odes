"""Accelerated stability modelling toolkit.

Layout
------
- ``src.numerics``     RK4, finite differences and small linear-algebra helpers.
- ``src.grid``         the state grid the trajectories live on, and the observation operators.
- ``src.model``        the Šesták–Berggren model, its parameterisations and the model presets.
- ``src.estimators``   local covariances of the NLS and of the two tracking estimators.
- ``src.reparam``      re-expressions of the rate parameter (centred, reference conversion, ln A).
- ``src.design``       experimental designs: representation, criteria, exchange algorithm.
- ``src.sensitivity``  local sensitivity analysis of the trajectories: effects, shares, summaries.
- ``src.dashboard``    the Streamlit app (one module per tool). The only package that imports
                       Streamlit: everything above can be used from scripts and tests.
"""
