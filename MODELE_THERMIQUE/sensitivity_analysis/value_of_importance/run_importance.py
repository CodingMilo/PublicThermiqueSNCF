import numpy as np
from joblib import Parallel, delayed
import time
import copy

from sensitivity_analysis.exceptions import AnalysisStopped

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from scipy.stats import qmc

from .save_importance import save_sklearn_results
from .plot_importance import plot_sklearn_importance


def run_sklearn_sensitivity(
    base_timeserie,
    base_param_mgr,
    base_solver_params,
    base_model,
    wrapper_class,
    N=1000,
    n_jobs=-1,
    partial_results=None,
    save_callback=None,
    should_stop=None,
    persist_artifacts=False,
):
    """
    Analyse de sensibilite basee sur un meta-modele (Random Forest)
    et l'importance par permutation.
    """
    print(f"--- Preparation de l'analyse Scikit-Learn (N={N} simulations) ---")

    active_params = [p for p in base_param_mgr._specs.values() if not p.is_fixed]
    names = [p.name for p in active_params]
    bounds = np.array([p.bounds for p in active_params])
    D = len(names)

    print(f"Nombre de parametres : {D}")

    sampler = qmc.LatinHypercube(d=D, seed=42)
    sample = sampler.random(n=N)
    X = qmc.scale(sample, bounds[:, 0], bounds[:, 1])

    print(f"Generation du plan d'experience (LHS) de {N} points.")

    def evaluate_sample(x_vector):
        local_mgr = copy.deepcopy(base_param_mgr)
        local_wrapper = wrapper_class(base_timeserie, local_mgr, base_solver_params, base_model)
        return local_wrapper.max_value(x_vector)

    Y = list(partial_results) if partial_results is not None else []
    if partial_results is not None:
        print(f"Reprise a partir de {len(Y)} resultats existants.")

    def stop_requested():
        return bool(should_stop and should_stop())

    start_idx = len(Y)
    if start_idx < N:
        print(
            f"Lancement de {N - start_idx} simulations sur "
            f"{n_jobs if n_jobs != -1 else 'tous les'} coeurs..."
        )
        start_time = time.time()

        batch_size = 100
        for i in range(start_idx, N, batch_size):
            if stop_requested():
                if save_callback:
                    save_callback(Y)
                raise AnalysisStopped("Analyse d'importance arretee proprement par l'utilisateur.")

            end_i = min(i + batch_size, N)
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
                raise AnalysisStopped("Analyse d'importance arretee proprement par l'utilisateur.")

        elapsed_time = time.time() - start_time
        print(f"Simulations terminees en {elapsed_time/60:.2f} minutes.")

    Y = np.array(Y)

    print("--- Entrainement du modele de substitution (Random Forest) ---")
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=n_jobs)
    rf.fit(X_train, y_train)

    score = rf.score(X_test, y_test)
    print(f"Qualite du meta-modele (R2 score) : {score:.4f}")
    if score < 0.7:
        print("/!\\ ATTENTION : Le modele Random Forest predit mal votre simulation.")
        print("    Les indices de sensibilite risquent d'etre peu fiables.")

    print("Calcul de l'importance par permutation...")
    rf_full = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=n_jobs)
    rf_full.fit(X, Y)

    result = permutation_importance(
        rf_full,
        X,
        Y,
        n_repeats=10,
        random_state=42,
        n_jobs=n_jobs,
    )

    df_results = save_sklearn_results(names, result.importances_mean, result.importances_std)
    if persist_artifacts:
        plot_sklearn_importance(df_results)

    return df_results
