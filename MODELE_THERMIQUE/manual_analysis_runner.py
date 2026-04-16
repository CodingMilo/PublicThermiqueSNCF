from typing import Any, Dict, List, Union

import pandas as pd

from dashboard.services.simulation_service import SimulationService


ParamInput = Union[pd.DataFrame, List[Dict[str, Any]]]


def _to_param_records(param_data: ParamInput) -> List[Dict[str, Any]]:
    if isinstance(param_data, pd.DataFrame):
        return param_data.to_dict("records")
    return param_data


def run_shap_cached(
    station_name: str,
    target_year: int,
    target_month: int,
    active_terms: Dict[str, bool],
    param_data: ParamInput,
    solver_params: Dict[str, Any],
    n_samples: int = 1000,
):
    """Run SHAP with the same hashing/persistence pipeline as dashboard."""
    service = SimulationService()
    return service.run_shap(
        station_name,
        target_year,
        target_month,
        active_terms,
        _to_param_records(param_data),
        solver_params,
        n_samples,
    )


def run_importance_cached(
    station_name: str,
    target_year: int,
    target_month: int,
    active_terms: Dict[str, bool],
    param_data: ParamInput,
    solver_params: Dict[str, Any],
    n_simulations: int = 2000,
):
    """Run permutation importance with the same hashing/persistence pipeline as dashboard."""
    service = SimulationService()
    return service.run_importance(
        station_name,
        target_year,
        target_month,
        active_terms,
        _to_param_records(param_data),
        solver_params,
        n_simulations,
    )


def run_sobol_cached(
    station_name: str,
    target_year: int,
    target_month: int,
    active_terms: Dict[str, bool],
    param_data: ParamInput,
    solver_params: Dict[str, Any],
    n_base_samples: int = 1024,
):
    """Run Sobol with the same hashing/persistence pipeline as dashboard."""
    service = SimulationService()
    return service.run_sobol(
        station_name,
        target_year,
        target_month,
        active_terms,
        _to_param_records(param_data),
        solver_params,
        n_base_samples,
    )


def run_inference_cached(
    station_name: str,
    target_year: int,
    target_month: int,
    active_terms: Dict[str, bool],
    param_data: ParamInput,
    solver_params: Dict[str, Any],
    n_draws: int = 4000,
    n_tune: int = 1000,
):
    """Run inference with the same hashing/persistence pipeline as dashboard."""
    service = SimulationService()
    return service.run_inference(
        station_name,
        target_year,
        target_month,
        active_terms,
        _to_param_records(param_data),
        solver_params,
        n_draws,
        n_tune,
    )
