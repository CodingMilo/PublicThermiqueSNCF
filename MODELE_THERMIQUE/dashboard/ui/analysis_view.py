import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from dashboard.ui.analysis_plots import plot_sobol_indices_plotly, plot_sobol_heatmap_plotly, plot_importance_plotly
from dashboard.ui.log_utils import StreamlitLogRedirector
from sensitivity_analysis.exceptions import AnalysisStopped


def _get_arviz():
    import arviz as az
    return az


def _get_shap():
    import shap
    return shap


def _get_analysis_executor():
    if "analysis_executor" not in st.session_state:
        st.session_state.analysis_executor = ThreadPoolExecutor(max_workers=3)
    return st.session_state.analysis_executor


def _append_ui_log(log_key, msg):
    if log_key not in st.session_state:
        st.session_state[log_key] = []
    st.session_state[log_key].append(msg)
    if len(st.session_state[log_key]) > 200:
        st.session_state[log_key] = st.session_state[log_key][-200:]


def _render_ui_log(log_key):
    logs = st.session_state.get(log_key, [])
    if logs:
        st.caption("Journal d'execution")
        st.code("\n".join(logs[-50:]))


def _build_analysis_config(service, analysis_name, station, target_year, target_month, active_terms, params_df, solver_params, size_value):
    filtered_param_data = service._sensitivity._filter_param_data(active_terms, params_df.to_dict('records'))
    # Identique point pour point au dictionnaire 'config' généré dans run_shap, run_sobol, etc.
    config = {
        "station_name": station,
        "target_year": target_year,
        "target_month": target_month,
        "active_terms": active_terms,
        "solver_params": solver_params,
        "parameters": filtered_param_data,
        "analysis_type": analysis_name,
    }
    if analysis_name == "shap":
        config["n_samples"] = size_value
    else:
        config["N"] = size_value
    return config


def _partial_count(partial, analysis_name):
    if partial is None:
        return 0
    if analysis_name == "shap" and isinstance(partial, dict):
        return int(partial.get("explained_rows_done", 0))
    if isinstance(partial, dict):
        memo_points = partial.get("memo_points")
        if isinstance(memo_points, list):
            return len(memo_points)
        return len(partial)
    if isinstance(partial, list):
        return len(partial)
    return 0


def _handle_background_analysis(analysis_name, result_state_key, service, config):
    future_key = f"{analysis_name}_future"
    stop_key = f"{analysis_name}_stop_event"
    error_key = f"{analysis_name}_error"
    log_key = f"{analysis_name}_ui_logs"
    last_count_key = f"{analysis_name}_last_partial_count"

    future = st.session_state.get(future_key)
    if future is None:
        _render_ui_log(log_key)
        return False

    if future.done():
        try:
            st.session_state[result_state_key] = future.result()
            st.success(f"Analyse {analysis_name.upper()} terminée.")
            _append_ui_log(log_key, f"{analysis_name.upper()} terminee: resultat final en cache.")
            if error_key in st.session_state:
                del st.session_state[error_key]
        except AnalysisStopped:
            st.info(f"Analyse {analysis_name.upper()} arrêtée proprement. Relancez pour reprendre depuis l'état partiel.")
            _append_ui_log(log_key, f"{analysis_name.upper()} arretee proprement.")
        except Exception as exc:
            st.session_state[error_key] = str(exc)
            st.error(f"Erreur pendant l'analyse {analysis_name.upper()} : {exc}")
            _append_ui_log(log_key, f"Erreur {analysis_name.upper()}: {exc}")
        finally:
            if future_key in st.session_state:
                del st.session_state[future_key]
            if stop_key in st.session_state:
                del st.session_state[stop_key]
            if last_count_key in st.session_state:
                del st.session_state[last_count_key]
        _render_ui_log(log_key)
        return False

    stop_event = st.session_state.get(stop_key)
    if stop_event is None:
        stop_event = threading.Event()
        st.session_state[stop_key] = stop_event

    if stop_event.is_set():
        st.warning(f"Arrêt demandé pour {analysis_name.upper()}... finalisation en cours.")
    else:
        st.warning(f"Analyse {analysis_name.upper()} en cours...")
        partial = service._sensitivity.result_manager.get_partial_result(config, analysis_name)
        count = _partial_count(partial, analysis_name)
        prev_count = st.session_state.get(last_count_key)
        if prev_count != count:
            st.session_state[last_count_key] = count
            
            # Recalcul de expected_total
            if analysis_name == "shap":
                expected_total = int(config.get("n_samples", 1))
            elif analysis_name == "sobol":
                active_param_count = len([p for p in config["parameters"] if not p.get("is_fixed", False)])
                expected_total = int(config.get("N", 1)) * (2 * active_param_count + 2)
            else:
                expected_total = int(config.get("N", 1))
                
            expected_total = max(1, expected_total)
            pct = min(99, int((count * 100) / expected_total))
            if analysis_name == "shap":
                _append_ui_log(log_key, f"Progression SHAP: {pct}% ({count}/{expected_total} echantillons expliques)")
            else:
                _append_ui_log(log_key, f"Progression {analysis_name.upper()}: {pct}% ({count}/{expected_total} evaluations)")

    if st.button(f"Arrêter {analysis_name.upper()} proprement", key=f"btn_stop_{analysis_name}"):
        stop_event.set()
        _append_ui_log(log_key, f"Arret demande pour {analysis_name.upper()}...")
        st.rerun()

    _render_ui_log(log_key)

    # Rafraîchit l'UI pour suivre l'état de la tâche de fond.
    time.sleep(1)
    st.rerun()
    return True

def render_analysis(service, station, target_year, target_month, month_name, active_terms, params_df, solver_params):
    st.header("Analyses Avancées")
    
    tab_sens, tab_importance = st.tabs(["Analyse de sensibilité (Bayésien)", "Analyse importance des variables"])
    
    with tab_sens:
        render_inference(service, station, target_year, target_month, active_terms, params_df, solver_params)
        
    with tab_importance:
        sub_shap, sub_imp, sub_sobol = st.tabs(["SHAP", "Values of Importance", "Sobol"])
        
        with sub_shap:
            render_shap(service, station, target_year, target_month, active_terms, params_df, solver_params)
            
        with sub_imp:
            render_importance(service, station, target_year, target_month, active_terms, params_df, solver_params)
            
        with sub_sobol:
            render_sobol(service, station, target_year, target_month, active_terms, params_df, solver_params)

def render_inference(service, station, target_year, target_month, active_terms, params_df, solver_params):
    st.subheader("Inférence Bayésienne")
    col1, col2 = st.columns(2)
    n_draws = col1.number_input("Nombre de tirages (n_draws)", value=4000, step=100, key="n_draws_inference")
    n_tune = col2.number_input("Nombre de pas d'adaptation (n_tune)", value=1000, step=100, key="n_tune_inference")
    
    if st.button("Lancer l'Inférence", key="btn_inference"):
        log_container = st.empty()
        with StreamlitLogRedirector(log_container):
            with st.spinner("Inférence en cours... Cela peut être très long."):
                res = service.run_inference(station, target_year, target_month, active_terms, params_df.to_dict('records'), solver_params, n_draws, n_tune)
                st.session_state.last_inference = res
            
    if 'last_inference' in st.session_state:
        az = _get_arviz()
        trace = st.session_state.last_inference['output']
        var_names = [
            p['name']
            for p in st.session_state.last_inference['config']['parameters']
            if not p.get('is_fixed', False)
        ]
        if "sigma" in trace.posterior:
            var_names.append("sigma")
            
        st.write("### Résumé Statistique")
        st.write(az.summary(trace, var_names=var_names))
        
        if len(var_names) > 0:
            st.write("### Posterior Distributions")
            fig, ax = plt.subplots(len(var_names), 1, figsize=(10, 3 * len(var_names)), squeeze=False)
            az.plot_posterior(trace, var_names=var_names, ax=ax)
            st.pyplot(fig)
            
            st.write("### Trace Plots")
            # plot_trace returns the axes, we need to get the figure
            axes = az.plot_trace(trace, var_names=var_names)
            st.pyplot(axes.ravel()[0].figure)

def render_shap(service, station, target_year, target_month, active_terms, params_df, solver_params):
    st.subheader("Analyse SHAP")
    n_samples = st.number_input("Nombre d'échantillons", value=1000, step=50, key="n_samples_shap")
    config = _build_analysis_config(service, "shap", station, target_year, target_month, active_terms, params_df, solver_params, n_samples)

    if _handle_background_analysis("shap", "last_shap", service, config):
        return

    can_start = "shap_future" not in st.session_state
    
    if st.button("Lancer l'Analyse SHAP", key="btn_shap", disabled=not can_start):
        stop_event = threading.Event()
        st.session_state.shap_ui_logs = ["Demarrage SHAP..."]
        future = _get_analysis_executor().submit(
            service.run_shap,
            station,
            target_year,
            target_month,
            active_terms,
            params_df.to_dict('records'),
            solver_params,
            n_samples,
            stop_event=stop_event
        )
        st.session_state.shap_stop_event = stop_event
        st.session_state.shap_future = future
        st.rerun()
            
    if 'last_shap' in st.session_state:
        shap = _get_shap()
        data = st.session_state.last_shap['output']
        shap_values = np.array(data['shap_values'])
        X_df = pd.DataFrame(data['X_df'])
        
        st.write("### Importance Globale (Bar Plot)")
        fig_shap, ax_shap = plt.subplots()
        shap.summary_plot(shap_values, X_df, plot_type="bar", show=False)
        st.pyplot(fig_shap)
        
        st.write("### Impact sur la RMSE (Beeswarm Plot)")
        fig_shap2, ax_shap2 = plt.subplots()
        shap.summary_plot(shap_values, X_df, show=False)
        st.pyplot(fig_shap2)

        with st.expander("Voir les valeurs brutes"):
            shap_df = pd.DataFrame({
                "Paramètre": data['param_names'],
                "Mean |SHAP|": np.abs(data['shap_values']).mean(axis=0)
            }).sort_values("Mean |SHAP|", ascending=False)
            st.table(shap_df)

def render_importance(service, station, target_year, target_month, active_terms, params_df, solver_params):
    st.subheader("Analyse Importance des Variables (Permutation)")
    N = st.number_input("Nombre de simulations (N)", value=2000, step=100, key="n_sim_imp")
    config = _build_analysis_config(service, "importance", station, target_year, target_month, active_terms, params_df, solver_params, N)

    if _handle_background_analysis("importance", "last_importance", service, config):
        return

    can_start = "importance_future" not in st.session_state
    
    if st.button("Lancer l'Analyse d'Importance", key="btn_imp", disabled=not can_start):
        stop_event = threading.Event()
        st.session_state.importance_ui_logs = ["Demarrage importance..."]
        future = _get_analysis_executor().submit(
            service.run_importance,
            station,
            target_year,
            target_month,
            active_terms,
            params_df.to_dict('records'),
            solver_params,
            N,
            stop_event=stop_event
        )
        st.session_state.importance_stop_event = stop_event
        st.session_state.importance_future = future
        st.rerun()
            
    if 'last_importance' in st.session_state:
        fig = plot_importance_plotly(st.session_state.last_importance['output'])
        st.plotly_chart(fig, width="stretch")

def render_sobol(service, station, target_year, target_month, active_terms, params_df, solver_params):
    st.subheader("Analyse de Sensibilité Sobol")
    N = st.number_input("Nombre de simulations de base (N)", value=1024, step=64, key="n_sim_sobol")
    config = _build_analysis_config(service, "sobol", station, target_year, target_month, active_terms, params_df, solver_params, N)

    if _handle_background_analysis("sobol", "last_sobol", service, config):
        return

    can_start = "sobol_future" not in st.session_state
    
    if st.button("Lancer l'Analyse de Sobol", key="btn_sobol", disabled=not can_start):
        stop_event = threading.Event()
        st.session_state.sobol_ui_logs = ["Demarrage Sobol..."]
        future = _get_analysis_executor().submit(
            service.run_sobol,
            station,
            target_year,
            target_month,
            active_terms,
            params_df.to_dict('records'),
            solver_params,
            N,
            stop_event=stop_event
        )
        st.session_state.sobol_stop_event = stop_event
        st.session_state.sobol_future = future
        st.rerun()
            
    if 'last_sobol' in st.session_state:
        res = st.session_state.last_sobol
        names = [p['name'] for p in res['config']['parameters'] if not p['is_fixed']]
        
        fig1 = plot_sobol_indices_plotly(res['output'], names)
        st.plotly_chart(fig1, width="stretch")
        
        if 'S2' in res['output']:
            fig2 = plot_sobol_heatmap_plotly(res['output'], names)
            if fig2:
                st.plotly_chart(fig2, width="stretch")
