import shap
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import time
import copy
from sensitivity_analysis.exceptions import AnalysisStopped
from .save_shap import save_shap_results
from .plot_shap import plot_shap_summary, plot_shap_bar

def run_shap_analysis(
    base_timeserie, 
    base_param_mgr, 
    base_solver_params, 
    base_model,
    wrapper_class, 
    n_samples=200,    # Nombre d'échantillons pour construire l'espace
    n_jobs=-1,
    partial_results=None,
    save_callback=None,
    should_stop=None,
    progress_callback=None,
    persist_artifacts=False
):
    """
    Analyse SHAP (SHapley Additive exPlanations) pour modèle boîte noire physique.
    Utilise KernelExplainer pour déterminer l'impact des paramètres sur la RMSE.
    """
    print(f"--- Préparation de l'analyse SHAP (Samples={n_samples}) ---")
    
    # 1. Extraction des variables actives et bornes
    active_params = [p for p in base_param_mgr._specs.values() if not p.is_fixed]
    names = [p.name for p in active_params]
    bounds = np.array([p.bounds for p in active_params]) # [[min, max], ...]
    D = len(names)

    print(f"Nombre de paramètres actifs : {D}")

    # 2. Génération d'un dataset représentatif (X)
    np.random.seed(42)
    X_raw = np.random.uniform(
        low=bounds[:, 0], 
        high=bounds[:, 1], 
        size=(n_samples, D)
    )
    X_df = pd.DataFrame(X_raw, columns=names)

    # 3. Définition de la fonction de prédiction pour SHAP avec reprise possible
    memo_y = {}
    if partial_results:
        memo_y = partial_results
        print(f"Reprise avec {len(memo_y)} résultats SHAP mémoïsés.")

    def stop_requested():
        return bool(should_stop and should_stop())

    def predict_wrapper(x_matrix):
        if stop_requested():
            if save_callback:
                save_callback(memo_y)
            raise AnalysisStopped("Analyse SHAP arrêtée proprement par l'utilisateur.")

        results = []
        to_compute = []
        compute_indices = []
        for i, row in enumerate(x_matrix):
            row_key = tuple(row)
            if row_key in memo_y:
                results.append(memo_y[row_key])
            else:
                results.append(None)
                to_compute.append(row)
                compute_indices.append(i)

        if to_compute:
            def evaluate_single_row(x_vector):
                local_mgr = copy.deepcopy(base_param_mgr)
                local_wrapper = wrapper_class(base_timeserie, local_mgr, base_solver_params, base_model)
                return local_wrapper.max_value(x_vector)

            chunk_size = 50
            for j in range(0, len(to_compute), chunk_size):
                if stop_requested():
                    if save_callback:
                        save_callback(memo_y)
                    raise AnalysisStopped("Analyse SHAP arrêtée proprement par l'utilisateur.")

                chunk_rows = to_compute[j:j + chunk_size]
                chunk_indices = compute_indices[j:j + chunk_size]

                computed_values = Parallel(n_jobs=n_jobs)(
                    delayed(evaluate_single_row)(row) for row in chunk_rows
                )

                for idx, val in zip(chunk_indices, computed_values):
                    results[idx] = val
                    memo_y[tuple(x_matrix[idx])] = val

                if save_callback:
                    save_callback(memo_y)

        return np.array(results)

    # 4. Configuration du KernelExplainer
    print("Initialisation du KernelExplainer...")
    
    # SHAP a besoin d'un "background" pour comparer. 
    # Pour un modèle physique, on prend souvent la médiane ou un sous-ensemble représentatif.
    # On utilise kmeans pour résumer le dataset en 10 profils types (accélère le calcul)
    background_summary = shap.kmeans(X_df, 10)
    
    explainer = shap.KernelExplainer(predict_wrapper, background_summary)

    # 5. Calcul des SHAP values
    # Attention : C'est l'étape coûteuse. 
    # nsamples='auto' laisse SHAP décider combien de perturbations faire par point.
    print(f"Calcul des SHAP values sur {n_samples} échantillons...")
    start_time = time.time()

    if stop_requested():
        if save_callback:
            save_callback(memo_y)
        raise AnalysisStopped("Analyse SHAP arrêtée proprement par l'utilisateur.")
    
    # On explique le dataset par paquets pour pouvoir remonter une progression fiable.
    # Réduit de 25 à 2 pour avoir une mise à jour très fluide dans Streamlit.
    row_batch_size = 3
    shap_chunks = []
    rows_done = 0

    for start in range(0, n_samples, row_batch_size):
        if stop_requested():
            if save_callback:
                save_callback(memo_y)
            raise AnalysisStopped("Analyse SHAP arrêtée proprement par l'utilisateur.")

        end = min(start + row_batch_size, n_samples)
        X_chunk = X_df.iloc[start:end]
        chunk_values = explainer.shap_values(X_chunk, nsamples=100)
        shap_chunks.append(np.array(chunk_values))
        rows_done = end

        if progress_callback:
            progress_callback(rows_done, n_samples)
        if save_callback:
            save_callback(memo_y)

    shap_values = np.vstack(shap_chunks) if shap_chunks else np.empty((0, D))
    
    elapsed_time = time.time() - start_time
    print(f"SHAP terminé en {elapsed_time/60:.2f} minutes.")

    if persist_artifacts:
        save_shap_results(shap_values, X_df, names)
        plot_shap_summary(explainer, shap_values, X_df)
        plot_shap_bar(explainer, shap_values, X_df)

    return shap_values, X_df
