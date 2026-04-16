import time
import numpy as np
import pandas as pd
from typing import Dict, Any
from optimization.optimization import OptimizationWrapper
from .base import BaseSimulationService

class CoreSimulationService(BaseSimulationService):
    def run_simulation(self, 
                       station_name: str, 
                       target_year: int,
                       target_month: int,
                       active_terms_dict: Dict[str, bool],
                       param_data: list, 
                       solver_params_dict: Dict[str, Any],
                       is_optimization: bool = False) -> Dict[str, Any]:
        filtered_param_data = self._filter_param_data(active_terms_dict, param_data)
        
        # 1. Construction de la config pour le hash
        cache_parameters = []
        for p in filtered_param_data:
            p_cache = {"name": p["name"], "is_fixed": p["is_fixed"]}
            if p["is_fixed"]:
                p_cache["value"] = p["value"]
            else:
                if is_optimization:
                    p_cache["min"] = p["min"]
                    p_cache["max"] = p["max"]
                else:
                    p_cache["value"] = p["value"]
            cache_parameters.append(p_cache)

        config = {
            "station_name": station_name,
            "target_year": target_year,
            "target_month": target_month,
            "active_terms": active_terms_dict,
            "solver_params": solver_params_dict,
            "parameters": cache_parameters,
            "is_optimization": is_optimization
        }
        
        # 2. Vérification du cache
        cached_result = self.result_manager.get_result(config)
        if cached_result:
            return cached_result

        # 3. Préparation des objets du modèle
        data = self.get_data(station_name, target_year, target_month)
        model_terms = self._prepare_active_terms(active_terms_dict)
        params = self._prepare_params(filtered_param_data)
        solver_conf = self._prepare_solver_params(solver_params_dict)
        
        optimizer = OptimizationWrapper(data, params, solver_conf, model_terms)
        
        start_time = time.time()
        
        # 4. Exécution
        if is_optimization:
            best_params_mgr, rmse = optimizer.run_optimization()
            t_sim = optimizer.one_simulation().tolist()
            best_params_list = [{"name": name, "value": spec.value} for name, spec in best_params_mgr._specs.items()]
        else:
            t_sim = optimizer.one_simulation().tolist()
            rmse = optimizer.objective_function(params.get_optimizable_vector()) if len(params.get_optimizable_vector()) > 0 else optimizer.objective_function(np.array([]))
            best_params_list = None

        execution_time = time.time() - start_time
        
        # 5. Préparation de la sortie
        output = {
            "rmse": float(rmse),
            "t_sim": t_sim,
            "best_params": best_params_list,
            "execution_time": execution_time,
            "index": pd.to_datetime(data.datetimes).strftime('%Y-%m-%d %H:%M:%S').tolist()
        }
        
        # 6. Sauvegarde
        self.result_manager.save_result(config, output)
        
        return {"config": config, "output": output}
