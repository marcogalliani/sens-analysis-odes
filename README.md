# Accelerated Stability Modeling Toolkit
This repo aims at implementing useful tools to explore various differential models to describe 
chemical degradation processes.

## Dashboard
A dashboard allows the user to explore the behaviour of a differential model. 

Features:
- **Curves visualization**: it displays the degradation curves related to the temperatures included in the study,
  extended beyond the study to the prediction target (the storage curve and the predicted value).
  The differential model is evaluated at the parameters specified by the user.
- **Design visualization**: it allows to select a specific design of the experiment from the dashboard and compute and 
  visualize the local optimal design at the specified model parameters (D, A, c, decorrelation, and c-optimal by
  simulation: the variance of the shelf-life prediction over parameter draws from the t distribution of the NLS
  estimates, instead of the delta method). The prediction target, the noise SD and the number of draws are set in
  the sidebar's Prediction section.
- **Correlation explorer**: it visualize the local correlation matrix for parameter estimators (Maximum Likelihood Estimator (NLS), 
  and the penalized estimators) for a specific design.
- **Local sensitivity analysis**: which parameter moves the degradation curves, and where along them, with no prior
  needed (unlike the global analysis of `docs/sens-analysis/sb_gsa.R`). One figure: the current design on top (as in
  the design editor) and, on the same time axis below it, one measure of one parameter per temperature. A vertical
  slider picks the parameter, a horizontal one the measure: the sensitivity function ∂y/∂ln θ, the effect of 1 SD
  of the NLS estimate on the current design (with its correlations, bounded by the SD of the prediction), and the
  percentage influence s²/Σs² at each time or cumulated over [0, t]. A third panel shows the composition of the
  influences of all parameters as 100%-stacked bars, one strip per temperature.

The tools share a single page, below the equations of the selected model: the degradation curves are drawn in the design editor, with the sampling runs on
top and the prediction target beyond the study, and the correlation matrices below it are recomputed after every change of the design. The sensitivity analysis closes the page. The Design tab holds
the editor and, below it, the optimal design; the Compare designs tab holds the comparison of designs.

### Execution
Create a virtual environment
```{python}
python3 -m venv .venv
source ${PWD}/.venv/bin/activate
```

Install the necessary dependencies within the environment
```{python}
pip install -r requirements.txt
```

Finally, run the application
```{bash}
python -m streamlit run sb_correlation.py
```

## Code structure
Structure:
- `sb_correlation.py`: entry point of the dashboard (it only calls `src.dashboard.app.main`)
- `src`: source code for the dashboard
  - `numerics.py`, `grid.py`: RK4 solver, finite differences, state grid and observation operators
  - `model/`: Šesták–Berggren model (`sb.py`), ODE solves (`solve.py`), output sensitivities (`sensitivities.py`)
    and the model presets (`presets.py`: the general SB model and the AccelStab one-exponent model of `docs/examples`)
  - `estimators/`: local covariances of the NLS estimator (`nls.py`), of the penalized and
    profiling estimators (`tracking.py`), and the resulting correlation matrices (`correlations.py`)
  - `sensitivity.py`: local sensitivity analysis of the trajectories (effects, shares, cumulative shares,
    correlation-aware 1 SD effects, summaries over the window and over the runs of a design)
  - `reparam.py`: rate re-parameterisations (k_ref at the reference temperature that decorrelates it from Ea, reference conversions, AccelStab's k1 = ln A, k2 = Ea/R)
  - `design/`: experimental designs (`runs.py`), optimality criteria (D, A, c, decorrelation; `criteria.py`),
    the Fedorov exchange algorithm with replicates (`exchange.py`) and the simulated prediction variance of the
    c-optimal design by simulation (`simulation.py`)
  - `dashboard/`: Streamlit app on a single page (`app.py`): the sidebar, one file per tool in `sections/`
    (`model.py`, `editor.py`, `optimal.py`, `compare.py`, `correlations.py`, `sensitivity.py`), plots, cached computations,
    design state and the interactive components (`components/`: design editor, sensitivity view)
- `tests`: numerical checks (`python tests/test_core.py`), including the reproduction of the optimal designs
  of `docs/examples/opt_designs.R`
- `docs`: notes on the estimators and the rate re-parameterisation; `docs/examples` contains the R scripts
  for the optimal design of AccelStab's model; `docs/sens-analysis` holds a variance-based (global) sensitivity
  analysis in R and lecture notes on sensitivity analysis

## Future developments
- make the model definition customizable, using third-party mathematical engine to input the ODE model of interest  