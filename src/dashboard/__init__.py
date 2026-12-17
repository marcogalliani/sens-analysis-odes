"""Streamlit dashboard.

  app.py          entry: sidebar + the single page (design tabs, correlations below)
  sidebar.py      Model / Parameters / Estimation sections → Context
  state.py        the experimental design in session state, and its edit callbacks
  cache.py        cached wrappers around the core library
  plots.py        correlation heatmaps, curves and design maps (Altair)
  widgets.py      slider/persistence helpers
  sections/       one module per tool: model, editor, optimal, compare, shelf_life, correlations
  components/     the interactive design editor (HTML/CSS/JS custom component)
"""
