import numpy as np
from joblib import Parallel, delayed
import time

from sensitivity_analysis.exceptions import AnalysisStopped
from SALib.sample import saltelli
from SALib.analyze import sobol

from .save_sobol import save_results_csv
from .plot_sobol import plot_sobol_indices, plot_second_order_heatmap


def run_sobol_analysis(
    base_timeserie,
    base_param_mgr,
    base_solver_params,
    base_model,
    wrapper_class,
    N=1024,
    n_jobs=-1,
    partial_results=None,
    save_callback=None,
    should_stop=None,
    persist_artifacts=False,
):
    """
    Analyse de sensibilite Sobol complete (1er ordre, total + interactions).
    """
    print(f"--- Preparation de l'analyse de Sobol (N={N}, second ordre actif) ---")

    active_params = [p for p in base_param_mgr._specs.values() if not p.is_fixed]
    names = [p.name for p in active_params]
    bounds = [p.bounds for p in active_params]

    problem = {
        "num_vars": len(names),
        "names": names,
        "bounds": bounds,
    }

    np.random.seed(42)
    X = saltelli.sample(problem, N, calc_second_order=True)
    total_sims = X.shape[0]
    print(f"Nombre de parametres : {len(names)}")
    print(f"Generation de {total_sims} simulations.")

    def evaluate_sample(x_vector):
        import copy

        local_mgr = copy.deepcopy(base_param_mgr)
        local_wrapper = wrapper_class(base_timeserie, local_mgr, base_solver_params, base_model)
        return local_wrapper.max_value(x_vector)

    Y = list(partial_results) if partial_results is not None else []
    if partial_results is not None:
        print(f"Reprise a partir de {len(Y)} resultats existants.")

    def stop_requested():
        return bool(should_stop and should_stop())

    start_idx = len(Y)
    if start_idx < total_sims:
        print(
            f"Lancement de {total_sims - start_idx} simulations sur "
            f"{n_jobs if n_jobs != -1 else 'tous les'} coeurs..."
        )
        start_time = time.time()

        batch_size = 100
        for i in range(start_idx, total_sims, batch_size):
            if stop_requested():
                if save_callback:
                    save_callback(Y)
                raise AnalysisStopped("Analyse Sobol arretee proprement par l'utilisateur.")

            end_i = min(i + batch_size, total_sims)
            batch_X = X[i:end_i]
            batch_Y = Parallel(n_jobs=n_jobs, verbose=0)(
                delayed(evaluate_sample)(x) for x in batch_X
            )
            Y.extend(batch_Y)

            if save_callback:
                save_callback(Y)

            if stop_requested():
                if save_callback:
                    save_callback(Y)
                raise AnalysisStopped("Analyse Sobol arretee proprement par l'utilisateur.")

        elapsed_time = time.time() - start_time
        print(f"Simulations terminees en {elapsed_time/60:.2f} minutes.")

    Y = np.array(Y)
    print("Calcul des indices de sensibilite...")
    Si = sobol.analyze(problem, Y, calc_second_order=True)

    if persist_artifacts:
        save_results_csv(Si, problem)
        plot_sobol_indices(Si, problem)
        plot_second_order_heatmap(Si, problem)

    return Si
