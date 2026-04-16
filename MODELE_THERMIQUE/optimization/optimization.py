import numpy as np
import time
import logging
from scipy.optimize import differential_evolution, minimize, dual_annealing
from typing import Tuple, Any
from scipy.stats import qmc


import model.engine_model as EM
import model.utils_model as UM
import model.physical_constants as PC
from model.parameters import ParameterManager
from dataclasses import dataclass   
from utils_analyze import utils as utils
from model.thermal_model import ActiveTerms



@dataclass
class SolverParams :
    dt_solver: float
    solver_type_differential_equation : str # euler ou rk4
    solver_type_optimization : str # genetic ou multi_start
    max_iter_optimization : int
    N_size : int


# Setup Logging
logger = logging.getLogger(__name__)

class OptimizationWrapper:

    def __init__(self, timeserie, param_mgr: ParameterManager, solver_params, model : ActiveTerms):
        self.timeserie = timeserie
        self.param_manager = param_mgr
        self.solver_params = solver_params
        self.model = model
        
        self.meteo_tuple = (
            np.ascontiguousarray(timeserie.T_air_C + PC.T_REF_K),
            np.ascontiguousarray(timeserie.solar),
            np.ascontiguousarray(timeserie.wind),
            np.ascontiguousarray(timeserie.neb),
            np.ascontiguousarray(timeserie.humidity)
        )
        self.T0 = timeserie.T_rail_C[0] + PC.T_REF_K if not np.isnan(timeserie.T_rail_C[0]) else self.meteo_tuple[0][0]
        self.targets = timeserie.T_rail_C
        
        self.idx_map = UM.create_index_map(list(self.param_manager._specs.keys()))
        index_map = self.param_manager.get_index_map()
        self.hour_lag_idx = index_map.get("hour_lag", -1)
        self.hour_tau_idx = index_map.get("hour_tau", -1)
        
        # Conversion str -> int pour le solver type (plus rapide en numba)
        self.solver_type_int = 1 if solver_params.solver_type_differential_equation == "rk4" else 0

    def one_simulation(self, x: np.ndarray = None) -> np.ndarray:
        """
        Lance une simulation unique avec les paramètres 
        actuels stockés dans le ParameterManager.
        Retourne la température en °C.
        """
        if x is not None:
            self.param_manager.update_from_vector(x)
        full_params = self.param_manager.to_array()
        T_sim_K = EM.run_simulation_engine(
            self.T0,
            self.meteo_tuple,
            full_params,
            self.idx_map,
            dt_data=600.0,
            model=self.model,
            dt_solver=self.solver_params.dt_solver,
            solver_type=self.solver_type_int,
            hour_lag_idx=self.hour_lag_idx,
            hour_tau_idx=self.hour_tau_idx
        )
        return T_sim_K - PC.T_REF_K
    
    def objective_function(self, x: np.ndarray) -> float:
        T_sim_C = self.one_simulation(x)
        return utils.compute_rmse(T_sim_C, self.targets)
    
    def max_value(self, x: np.ndarray) -> float:
        T_sim_C = self.one_simulation(x)
        return np.max(T_sim_C)
    
    def run_optimization(self) -> Tuple[ParameterManager, float]:
        """Lance l'optimisation."""
        x0 = self.param_manager.get_optimizable_vector()
        bounds = self.param_manager.get_optimizable_bounds()
        
        logger.info(f"Début optimisation sur {len(x0)} paramètres variables.")
        start = time.time()
        
        if self.solver_params.solver_type_optimization == 'genetic':
            res = differential_evolution(
                self.objective_function, 
                bounds, 
                maxiter=self.solver_params.max_iter_optimization,
                popsize=self.solver_params.N_size,
                workers=1,
                disp=True
            )
        elif self.solver_params.solver_type_optimization == "multi_start":
            res = run_multi_start(
                objective_fn=self.objective_function,
                bounds=bounds,
                x0=x0,
                n_starts=self.solver_params.max_iter_optimization,
                method="L-BFGS-B",
                options={"maxiter": self.solver_params.N_size}
            )
        elif self.solver_params.solver_type_optimization == "annealing":
            res = dual_annealing(
                self.objective_function,
                bounds=bounds,
                x0=x0,
                maxiter=self.solver_params.max_iter_optimization,
                seed=None,
                minimizer_kwargs={
                    "method": "L-BFGS-B",
                    "options": {"maxiter": self.solver_params.N_size}
                }
            )
        elif self.solver_params.solver_type_optimization == "hypercube":
                # Stratégie : Sampling intelligent (LHS) + Descente locale (L-BFGS-B)
                # Idéal pour votre cas à 13 paramètres : couvre mieux l'espace que le random pur.
                res = run_hypercube_optimization(
                    objective_fn=self.objective_function,
                    bounds=bounds,
                    x0=x0,
                    n_starts=self.solver_params.max_iter_optimization, # Nombre de points de départ
                    max_iter_local=self.solver_params.N_size           # Max iter par descente locale
                )
        else:
            res = minimize(
                self.objective_function, 
                x0, 
                bounds=bounds, 
                method='L-BFGS-B'
            )
            
        self.param_manager.update_from_vector(res.x)
        
        logger.info(f"Optimisation finie en {time.time()-start:.2f}s. RMSE={res.fun:.4f}")
        return self.param_manager, res.fun
    
def run_multi_start(
    objective_fn,
    bounds,
    n_starts,
    x0=None,
    method="L-BFGS-B",
    options=None,
):
    """
    Lance plusieurs optimisations locales depuis différents points de départ
    et retourne le meilleur résultat scipy.
    rng = np.random.default_rng()
    """
    rng = np.random.default_rng()
    bounds = np.asarray(bounds)
    best_res = None
    starts = []

    if x0 is not None:
        starts.append(x0)

    for _ in range(n_starts - len(starts)):
        x_rand = rng.uniform(bounds[:, 0], bounds[:, 1])
        starts.append(x_rand)

    for i, x_start in enumerate(starts):
        logger.info(f"Multi-start {i+1}/{len(starts)}, best_res={best_res.fun if best_res is not None else 'None'}")

        res = minimize(
            objective_fn,
            x_start,
            bounds=bounds,
            method=method,
            options=options
        )

        if best_res is None or res.fun < best_res.fun:
            best_res = res
    return best_res

def run_hypercube_optimization(
    objective_fn,
    bounds,
    x0,
    n_starts: int,
    max_iter_local: int
):
    """
    Exécute un Multi-Start intelligent basé sur un Hypercube Latin (LHS).
    1. Génère 'n_starts' points initiaux qui couvrent uniformément l'espace N-dim.
    2. Force le 1er point à être 'x0' (la configuration actuelle) pour garantir non-régression.
    3. Lance une minimisation L-BFGS-B depuis chaque point.
    """
    # Conversion et préparation
    bounds = np.asarray(bounds)
    lower_bounds = bounds[:, 0]
    upper_bounds = bounds[:, 1]
    dim = bounds.shape[0]
    
    sampler = qmc.LatinHypercube(d=dim, optimization="random-cd")
    sample = sampler.random(n=n_starts)
    
    starting_points = qmc.scale(sample, lower_bounds, upper_bounds)
    
    if x0 is not None:
        starting_points[0] = x0
    best_res = None
    logger.info(f"Lancement Hypercube LHS avec {n_starts} points de départ...")

    for i, start_point in enumerate(starting_points):
        res = minimize(
            objective_fn,
            start_point,
            bounds=bounds,
            method='L-BFGS-B',
            options={'maxiter': max_iter_local}
        )
        
        if best_res is None or res.fun < best_res.fun:
            best_res = res
            logger.info(f"--> [LHS #{i+1}] Nouveau record RMSE: {best_res.fun:.4f}")
        elif (i + 1) % 5 == 0:
            logger.info(f"    [LHS #{i+1}/{n_starts}] Run terminé (RMSE: {res.fun:.4f})")

    return best_res