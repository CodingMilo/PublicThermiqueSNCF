from typing import Dict, Any
import logging
from .base import BaseSimulationService
from optimization.inference import run_bayesian_inference


logger = logging.getLogger(__name__)


class InferenceService(BaseSimulationService):
    def run_inference(self, station_name, target_year, target_month, active_terms_dict, param_data, solver_params_dict, n_draws=1000, n_tune=500):
        logger.info("[inference] Demande recue (station=%s, year=%s, month=%s, draws=%s, tune=%s)", station_name, target_year, target_month, n_draws, n_tune)
        filtered_param_data = self._filter_param_data(active_terms_dict, param_data)
        config = {
            "station_name": station_name,
            "target_year": target_year,
            "target_month": target_month,
            "active_terms": active_terms_dict,
            "solver_params": solver_params_dict,
            "parameters": filtered_param_data,
            "n_draws": n_draws,
            "n_tune": n_tune,
            "analysis_type": "inference"
        }
        
        cached = self.result_manager.get_result(config, "inference")
        if cached:
            logger.info("[inference] Cache final trouve, chargement immediat.")
            return cached

        logger.info("[inference] Aucun cache final, lancement du calcul bayesien.")

        data = self.get_data(station_name, target_year, target_month)
        params = self._prepare_params(filtered_param_data)
        solver_conf = self._prepare_solver_params(solver_params_dict)
        model_terms = self._prepare_active_terms(active_terms_dict)
        logger.info("[inference] Donnees et configuration modele chargees.")
        
        trace = run_bayesian_inference(data, solver_conf, params, model_terms, n_draws=n_draws, n_tune=n_tune)
        
        self.result_manager.save_result(config, trace, "inference")
        logger.info("[inference] Calcul termine, trace sauvegardee.")
        return {"config": config, "output": trace}
