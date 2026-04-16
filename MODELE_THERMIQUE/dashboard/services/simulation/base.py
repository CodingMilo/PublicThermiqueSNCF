import sys
import os
import numpy as np
from typing import Dict, Any
from data_treatment import main_loader as DT
from model.parameters import ParameterManager
from model.thermal_model import ActiveTerms
from optimization.optimization import SolverParams
from dashboard.services.result_manager import ResultManager
from .config import ParameterConfigService

class BaseSimulationService:
    def __init__(self):
        self.result_manager = ResultManager()
        
    def get_data(self, station_name: str, target_year: int, target_month: int):
        """Charge les données météo."""
        return DT.get_complete_data_for_simulation(
            station_name=station_name, 
            target_year=target_year,
            target_month=target_month,
        )

    def _prepare_params(self, param_data: list) -> ParameterManager:
        params = ParameterManager()
        for p in param_data:
            params.add(p['name'], min_val=p['min'], val=p['value'], max_val=p['max'], is_fixed=p['is_fixed'])
        return params

    def _filter_param_data(self, active_terms_dict: Dict[str, bool], param_data: list) -> list:
        """Ne garde que les paramètres utiles aux termes actifs."""
        needed = set(ParameterConfigService.get_params_for_terms(active_terms_dict))
        return [p for p in param_data if p['name'] in needed]

    def _prepare_solver_params(self, solver_params_dict: Dict[str, Any]) -> SolverParams:
        return SolverParams(
            dt_solver=solver_params_dict['dt_solver'],
            solver_type_differential_equation=solver_params_dict['solver_type_differential_equation'],
            solver_type_optimization=solver_params_dict['solver_type_optimization'],
            max_iter_optimization=solver_params_dict['max_iter_optimization'],
            N_size=solver_params_dict['N_size']
        )
    
    def _prepare_active_terms(self, active_terms_dict: Dict[str, bool]) -> ActiveTerms:
        return ActiveTerms(
            solar=active_terms_dict.get("solar", False),
            convection=active_terms_dict.get("convection", False),
            radiation=active_terms_dict.get("radiation", False),
            conduction=active_terms_dict.get("conduction", False),
            latent=active_terms_dict.get("latent", False)
        )
