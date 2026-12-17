"""Accelerated stability modelling toolkit — Streamlit entry point.

    python -m streamlit run sb_correlation.py

The app lives in src/dashboard (one module per tool) and the numerics in the Streamlit-free
packages of src/ (model, estimators, design, reparam).
"""

from src.dashboard.app import main

main()
