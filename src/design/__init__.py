"""Experimental design: representation, criteria and the exchange algorithm.

The per-run sensitivities the criteria are built from live in model.sensitivities.
"""

from .criteria import CRITERIA, InfoModel, criterion, design_metrics, efficiency_table
from .exchange import T0, from_runs, optimal_design, to_runs
from .runs import (data_temps, describe, factorial, mean_temperature, per_temperature,
                   runs_from_schedule, schedule_from_runs, tkey, uniform_times)
from .simulation import PredictionDraws, design_information
from ..model.sensitivities import design_sensitivities, prediction_sensitivity  # re-exported

__all__ = ["CRITERIA", "InfoModel", "PredictionDraws", "T0", "criterion", "data_temps",
           "describe", "design_information", "design_metrics", "design_sensitivities",
           "efficiency_table", "factorial", "from_runs", "mean_temperature", "optimal_design", "per_temperature", "prediction_sensitivity",
           "runs_from_schedule", "schedule_from_runs", "tkey", "to_runs", "uniform_times"]
