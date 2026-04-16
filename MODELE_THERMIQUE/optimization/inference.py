import pymc as pm
import pytensor.tensor as pt
from pytensor.graph import Op
import arviz as az
from optimization.optimization import OptimizationWrapper
import numpy as np
import os
import logging
import matplotlib.pyplot as plt
from typing import Tuple
import multiprocessing

import model.thermal_model as TM
import model.engine_model as EM
import model.physical_constants as PC

from model.parameters import ParameterManager
from data_treatment.main_loader import TimeSeries
from optimization.optimization import SolverParams


class DynamicRailOp(Op):
    """
    Opérateur PyTensor dynamique.
    Il se configure automatiquement selon le nombre de paramètres variables.
    """
    def __init__(self, wrapper: OptimizationWrapper):
        self.wrapper = wrapper
        specs = list(wrapper.param_manager._specs.values())
        self.variable_indices = [i for i, s in enumerate(specs) if not s.is_fixed]
        self.template_params = wrapper.param_manager.to_array()
        
        self.itypes = [pt.dvector] # On attend un vecteur de variables [theta1, theta2...]
        self.otypes = [pt.dvector] # On sort la température [T1, T2...]

    def perform(self, node, inputs, output_storage):
        theta = inputs[0] # Le vecteur des variables proposé par PyMC
        full_params = self.template_params.copy()
        
        full_params[self.variable_indices] = theta
        
        try:
            T_sim_K = EM.run_simulation_engine(
                self.wrapper.T0,
                self.wrapper.meteo_tuple,
                full_params,
                self.wrapper.idx_map,
                dt_data=600.0,
                dt_solver=self.wrapper.solver_params.dt_solver,
                solver_type=self.wrapper.solver_type_int,
                model=self.wrapper.model,
                hour_lag_idx=self.wrapper.hour_lag_idx,
                hour_tau_idx=self.wrapper.hour_tau_idx
            )
            T_res = T_sim_K - PC.T_REF_K

        except Exception:
            T_res = np.full_like(self.wrapper.targets, np.nan)
            
        output_storage[0][0] = T_res


def run_bayesian_inference(ts, solver_params, param_mgr: ParameterManager, model_terms: TM.ActiveTerms, n_draws=1000, n_tune=500):
    wrapper = OptimizationWrapper(ts, param_mgr, solver_params, model_terms)
    rail_op = DynamicRailOp(wrapper)
    available_cpus = multiprocessing.cpu_count()
    target_parallel = max(1, min(8, available_cpus))
    logging.info("Inference PyMC: utilisation de %s coeurs (detectes=%s)", target_parallel, available_cpus)
    total_steps = max(1, (n_draws + n_tune) * target_parallel)
    callback_state = {"count": 0, "last_pct": -1}

    def _progress_callback(*args, **kwargs):
        callback_state["count"] += 1
        pct = int((callback_state["count"] * 100) / total_steps)
        if pct >= callback_state["last_pct"] + 5:
            callback_state["last_pct"] = pct
            logging.info("Inference progression: %s%% (%s/%s)", pct, callback_state["count"], total_steps)

    active_specs = param_mgr.get_priors_config()
    
    with pm.Model() as model:
        vars_list = []
        for spec in active_specs:
            v = pm.Uniform(spec.name, lower=spec.min_val, upper=spec.max_val)
            vars_list.append(v)
        
        theta = pt.as_tensor_variable(vars_list)
        
        T_sim = rail_op(theta)
        
        sigma = pm.HalfNormal("sigma", sigma=1.0)
        
        pm.Normal(
            "likelihood",
            mu=T_sim,
            sigma=sigma,
            observed=wrapper.targets
        )
        
        trace = pm.sample(
            draws=n_draws,
            tune=n_tune,
            chains=target_parallel,
            cores=target_parallel,
            step=pm.Metropolis(),
            progressbar=True,
            callback=_progress_callback,
            return_inferencedata=True
        )
        
    return trace

def get_and_save_trace(
    output_file: str,
    ts : TimeSeries,
    solver_params : SolverParams,
    param_mgr: ParameterManager,
    model_terms: TM.ActiveTerms,
    overwrite: bool,
    n_draws : int,
    n_tune : int,
) -> az.InferenceData:

    """
    Vérifie si la trace existe. 
    - Si OUI : la charge.
    - Si NON : lance le calcul via run_bayesian_inference et sauvegarde le résultat.
    
    Les arguments **kwargs sont passés directement à run_bayesian_inference 
    (ex: n_draws, n_tune, cores).
    """
    
    # 1. Cas où on charge l'existant
    if os.path.exists(output_file) and not overwrite:
        logging.info(f"💾 Trace existante trouvée : '{output_file}'.")
        try:
            trace = az.from_netcdf(output_file)
            logging.info("✅ Trace chargée avec succès.")
            return trace
        except Exception as e:
            logging.warning(f"⚠️  Le fichier semble corrompu ({e}). Relance du calcul...")
    
    # 2. Cas où on doit calculer (Fichier absent OU overwrite=True OU fichier corrompu)
    if overwrite:
        logging.info("🔄 Mode 'Overwrite' activé : recalcul forcé.")
    else:
        logging.info(f"📂 Fichier '{output_file}' introuvable. Calcul nécessaire.")

    # Appel de la fonction de calcul en passant les kwargs (n_draws, etc.)
    trace = run_bayesian_inference(ts, solver_params, param_mgr, model_terms, n_draws, n_tune)

    
    # 3. Sauvegarde
    logging.info(f"💾 Sauvegarde de la nouvelle trace dans '{output_file}'...")
    trace.to_netcdf(output_file)
    
    return trace

def analyze_inference_results(
    trace: az.InferenceData, 
    param_mgr: ParameterManager,
    figsize: Tuple[int, int] = (12, 10)
):
    """
    Analyse dynamique des résultats MCMC.
    Récupère automatiquement les noms des variables depuis le ParameterManager.
    """
    
    # 1. Récupération dynamique des noms de variables
    # On prend ceux qui sont actifs dans le manager
    var_names = [p.name for p in param_mgr._specs.values() if not p.is_fixed]
    
    # On ajoute 'sigma' car il est défini manuellement dans le modèle PyMC (Likelihood)
    # On vérifie qu'il est bien dans la trace pour éviter une erreur si le modèle change
    if "sigma" in trace.posterior:
        var_names.append("sigma")
        
    print(f"Analyse des variables : {var_names}")

    # 2. Résumé Statistique (R-hat, Mean, SDI...)
    print("\n--- Résumé Statistique ---")
    summary = az.summary(trace, var_names=var_names)
    print(summary)
    
    # 3. Trace Plots (Diagnostics de convergence)
    print("\n--- Trace Plots (Convergence) ---")
    # rank_vlines est excellent pour vérifier la convergence des chaînes
    az.plot_trace(trace, var_names=var_names, kind="rank_vlines", compact=False)
    plt.tight_layout()
    plt.show()
    
    # 4. Posterior Plots (Intervalles de crédibilité)
    print("\n--- Posterior Plots (Distributions) ---")
    az.plot_posterior(
        trace, 
        var_names=var_names, 
        point_estimate='mean', 
        hdi_prob=0.95,
        figsize=(figsize[0], len(var_names) * 3) # Taille adaptative selon le nb de params
    )
    plt.tight_layout()
    plt.show()
    
    # 5. Pair Plot (Corrélations entre paramètres)
    # Utile pour voir si a_conv et b_conv sont corrélés par exemple
    print("\n--- Pair Plot (Corrélations) ---")
    if len(var_names) > 1:
        az.plot_pair(
            trace, 
            var_names=var_names, 
            kind='kde', 
            marginals=True,
            divergences=True # Affiche les points divergents en rouge
        )
        plt.show()
    else:
        print("Pas assez de variables pour un pair plot.")