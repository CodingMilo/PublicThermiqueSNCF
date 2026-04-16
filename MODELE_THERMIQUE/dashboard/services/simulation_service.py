from typing import Dict, Any, List
from .simulation.core import CoreSimulationService
from .simulation.sensitivity import SensitivityAnalysisService
from .simulation.inference import InferenceService
from .simulation.config import ParameterConfigService

class SimulationService:
    def __init__(self):
        self._core = CoreSimulationService()
        self._sensitivity = SensitivityAnalysisService()
        self._inference = InferenceService()
        self._config = ParameterConfigService()
        
    def get_data(self, station_name: str, target_year: int, target_month: int):
        return self._core.get_data(station_name, target_year, target_month)

    def run_simulation(self, *args, **kwargs):
        return self._core.run_simulation(*args, **kwargs)

    def run_sobol(self, *args, **kwargs):
        return self._sensitivity.run_sobol(*args, **kwargs)

    def run_shap(self, *args, **kwargs):
        return self._sensitivity.run_shap(*args, **kwargs)

    def run_importance(self, *args, **kwargs):
        return self._sensitivity.run_importance(*args, **kwargs)

    def run_inference(self, *args, **kwargs):
        return self._inference.run_inference(*args, **kwargs)

    def get_params_for_terms(self, active_terms: Dict[str, bool]) -> List[str]:
        return self._config.get_params_for_terms(active_terms)

    def get_default_params(self) -> List[Dict[str, Any]]:
        return self._config.get_default_params()
