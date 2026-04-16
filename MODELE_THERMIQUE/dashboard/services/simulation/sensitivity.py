import numpy as np
import ast
import logging
from typing import Dict, Any
from .base import BaseSimulationService
from optimization.optimization import OptimizationWrapper
from sensitivity_analysis.sobol.run_sobol import run_sobol_analysis
from sensitivity_analysis.shap.run_shap import run_shap_analysis
from sensitivity_analysis.value_of_importance.run_importance import run_sklearn_sensitivity


logger = logging.getLogger(__name__)


class SensitivityAnalysisService(BaseSimulationService):
    @staticmethod
    def _deserialize_shap_partial(partial_raw):
        if not partial_raw:
            return None, 0

        parsed = {}
        explained_rows_done = 0

        # Nouveau format robuste: [{"x": [...], "y": ...}, ...]
        if isinstance(partial_raw, dict) and isinstance(partial_raw.get("memo_points"), list):
            for item in partial_raw["memo_points"]:
                try:
                    key = tuple(float(x) for x in item["x"])
                    parsed[key] = item["y"]
                except Exception as exc:
                    logger.warning("[shap] Point partiel ignoré (format memo_points invalide): %s", exc)
            explained_rows_done = int(partial_raw.get("explained_rows_done", 0))
            return parsed, explained_rows_done

        # Ancien format: {"[x1, x2, ...]": y}
        if isinstance(partial_raw, dict):
            for k, v in partial_raw.items():
                try:
                    key_raw = ast.literal_eval(k)
                    key = tuple(float(x) for x in key_raw)
                    parsed[key] = v
                except Exception as exc:
                    logger.warning("[shap] Clé partielle ignorée (invalide: %s): %s", k, exc)
            return (parsed if parsed else None), 0

        logger.warning("[shap] Format de résultat partiel inconnu, reprise ignorée.")
        return None, 0

    @staticmethod
    def _serialize_shap_partial(memo_y, explained_rows_done=0, n_samples=0):
        return {
            "memo_points": [
                {"x": [float(x) for x in k], "y": v}
                for k, v in memo_y.items()
            ],
            "explained_rows_done": int(explained_rows_done),
            "n_samples": int(n_samples),
        }

    def run_sobol(self, station_name, target_year, target_month, active_terms_dict, param_data, solver_params_dict, N=256, stop_event=None):
        logger.info("[sobol] Demande recue (station=%s, year=%s, month=%s, N=%s)", station_name, target_year, target_month, N)
        filtered_param_data = self._filter_param_data(active_terms_dict, param_data)
        config = {
            "station_name": station_name,
            "target_year": target_year,
            "target_month": target_month,
            "active_terms": active_terms_dict,
            "solver_params": solver_params_dict,
            "parameters": filtered_param_data,
            "N": N,
            "analysis_type": "sobol"
        }
        
        cached = self.result_manager.get_result(config, "sobol")
        if cached:
            logger.info("[sobol] Cache final trouve, chargement immediat.")
            return cached

        partial = self.result_manager.get_partial_result(config, "sobol")
        if partial is not None:
            logger.info("[sobol] Reprise depuis un etat partiel (%s evaluations).", len(partial))
        else:
            logger.info("[sobol] Aucun etat partiel, demarrage d'un nouveau calcul.")

        data = self.get_data(station_name, target_year, target_month)
        params = self._prepare_params(filtered_param_data)
        solver_conf = self._prepare_solver_params(solver_params_dict)
        model_terms = self._prepare_active_terms(active_terms_dict)
        logger.info("[sobol] Donnees et configuration modele chargees.")
        
        def save_callback(Y):
            self.result_manager.save_partial_result(config, "sobol", Y)
            logger.info("[sobol] Sauvegarde intermediaire: %s evaluations.", len(Y))

        Si = run_sobol_analysis(
            data, 
            params, 
            solver_conf, 
            model_terms, 
            OptimizationWrapper, 
            N=N, 
            partial_results=partial, 
            save_callback=save_callback,
            should_stop=(lambda: stop_event.is_set()) if stop_event is not None else None
        )
        
        output = {k: v.tolist() if hasattr(v, 'tolist') else v for k, v in Si.items()}
        self.result_manager.save_result(config, output, "sobol")
        logger.info("[sobol] Calcul termine, resultat final sauvegarde.")
        return {"config": config, "output": output}

    def run_shap(self, station_name, target_year, target_month, active_terms_dict, param_data, solver_params_dict, n_samples=100, stop_event=None):
        logger.info("[shap] Demande recue (station=%s, year=%s, month=%s, n_samples=%s)", station_name, target_year, target_month, n_samples)
        filtered_param_data = self._filter_param_data(active_terms_dict, param_data)
        config = {
            "station_name": station_name,
            "target_year": target_year,
            "target_month": target_month,
            "active_terms": active_terms_dict,
            "solver_params": solver_params_dict,
            "parameters": filtered_param_data,
            "n_samples": n_samples,
            "analysis_type": "shap"
        }
        
        cached = self.result_manager.get_result(config, "shap")
        if cached:
            logger.info("[shap] Cache final trouve, chargement immediat.")
            return cached

        partial_raw = self.result_manager.get_partial_result(config, "shap")
        partial, explained_rows_done = self._deserialize_shap_partial(partial_raw)
        if partial is not None:
            logger.info("[shap] Reprise depuis un etat partiel (%s points memoises).", len(partial))
        else:
            logger.info("[shap] Aucun etat partiel, demarrage d'un nouveau calcul.")
        
        data = self.get_data(station_name, target_year, target_month)
        params = self._prepare_params(filtered_param_data)
        solver_conf = self._prepare_solver_params(solver_params_dict)
        model_terms = self._prepare_active_terms(active_terms_dict)
        logger.info("[shap] Donnees et configuration modele chargees.")
        
        progress_state = {"explained_rows_done": explained_rows_done}

        def save_callback(memo_y):
            serializable = self._serialize_shap_partial(
                memo_y,
                explained_rows_done=progress_state["explained_rows_done"],
                n_samples=n_samples,
            )
            self.result_manager.save_partial_result(config, "shap", serializable)

        def progress_callback(rows_done, total_rows):
            progress_state["explained_rows_done"] = rows_done
            logger.info("[shap] Progression: %s%% (%s/%s echantillons)", int((rows_done * 100) / max(1, total_rows)), rows_done, total_rows)

        shap_values, X_df = run_shap_analysis(
            data, 
            params, 
            solver_conf, 
            model_terms, 
            OptimizationWrapper, 
            n_samples=n_samples, 
            partial_results=partial, 
            save_callback=save_callback,
            should_stop=(lambda: stop_event.is_set()) if stop_event is not None else None,
            progress_callback=progress_callback,
        )
        
        output = {
            "shap_values": shap_values.tolist() if hasattr(shap_values, 'tolist') else shap_values,
            "X_df": X_df.to_dict('records') if hasattr(X_df, 'to_dict') else X_df,
            "param_names": [p['name'] for p in filtered_param_data if not p['is_fixed']]
        }
        self.result_manager.save_result(config, output, "shap")
        logger.info("[shap] Calcul termine, resultat final sauvegarde.")
        return {"config": config, "output": output}

    def run_importance(self, station_name, target_year, target_month, active_terms_dict, param_data, solver_params_dict, N=1000, stop_event=None):
        logger.info("[importance] Demande recue (station=%s, year=%s, month=%s, N=%s)", station_name, target_year, target_month, N)
        filtered_param_data = self._filter_param_data(active_terms_dict, param_data)
        config = {
            "station_name": station_name,
            "target_year": target_year,
            "target_month": target_month,
            "active_terms": active_terms_dict,
            "solver_params": solver_params_dict,
            "parameters": filtered_param_data,
            "N": N,
            "analysis_type": "importance"
        }
        
        cached = self.result_manager.get_result(config, "importance")
        if cached:
            logger.info("[importance] Cache final trouve, chargement immediat.")
            return cached

        partial = self.result_manager.get_partial_result(config, "importance")
        if partial is not None:
            logger.info("[importance] Reprise depuis un etat partiel (%s evaluations).", len(partial))
        else:
            logger.info("[importance] Aucun etat partiel, demarrage d'un nouveau calcul.")

        data = self.get_data(station_name, target_year, target_month)
        params = self._prepare_params(filtered_param_data)
        solver_conf = self._prepare_solver_params(solver_params_dict)
        model_terms = self._prepare_active_terms(active_terms_dict)
        logger.info("[importance] Donnees et configuration modele chargees.")
        
        def save_callback(Y):
            self.result_manager.save_partial_result(config, "importance", Y)
            logger.info("[importance] Sauvegarde intermediaire: %s evaluations.", len(Y))

        results_df = run_sklearn_sensitivity(
            base_timeserie=data, 
            base_param_mgr=params, 
            base_solver_params=solver_conf, 
            base_model=model_terms, 
            wrapper_class=OptimizationWrapper, 
            N=N,
            partial_results=partial, 
            save_callback=save_callback,
            should_stop=(lambda: stop_event.is_set()) if stop_event is not None else None
        )
        
        output = results_df.to_dict('records')
        self.result_manager.save_result(config, output, "importance")
        logger.info("[importance] Calcul termine, resultat final sauvegarde.")
        return {"config": config, "output": output}
