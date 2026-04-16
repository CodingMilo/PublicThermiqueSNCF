import streamlit as st
import pandas as pd
import sys
import os
import logging

# Configuration de la page
st.set_page_config(page_title="SNCF - Etude Thermique des Rails", layout="wide")

# Configuration des logs applicatifs (terminal + redirection Streamlit dans les actions).
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    stream=sys.stdout,
    force=True
)

# Ajout du path pour les imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dashboard.services.simulation_service import SimulationService
from dashboard.ui.sidebar import render_sidebar
from dashboard.ui.parameter_editor import render_parameter_editor
from dashboard.ui.results_view import render_results
from dashboard.ui.analysis_view import render_analysis
from dashboard.ui.log_utils import StreamlitLogRedirector

# Initialisation du service
if 'service' not in st.session_state:
    st.session_state.service = SimulationService()

service = st.session_state.service

# --- SIDEBAR ---
config = render_sidebar()
station = config["station"]
month_name = config["month_name"]
target_year = config["target_year"]
target_month = config["target_month"]
active_terms = config["active_terms"]
solver_params = config["solver_params"]

# --- MAIN PAGE ---
st.title("Dashboard Thermique des Rails")

# Onglets principaux
main_tab1, main_tab2 = st.tabs(["Simulations & Optimisations", "Analyses de Sensibilité & Importance"])

with main_tab1:
    # Réglage des Paramètres
    params_df = render_parameter_editor(service, active_terms)

    # --- DÉTECTION DE CHANGEMENT DE PARAMÈTRES ---
    # On invalide les affichages en mémoire locale lorsque les entrées coeur changent,
    # sans forcer un rerun global qui pourrait interrompre un clic d'analyse.
    core_inputs = {
        "station": station,
        "month_name": month_name,
        "target_year": target_year,
        "target_month": target_month,
        "active_terms": active_terms,
        "solver_params": solver_params,
        "params": params_df.to_dict('records')
    }

    if 'last_core_inputs' not in st.session_state:
        st.session_state.last_core_inputs = core_inputs

    if st.session_state.last_core_inputs != core_inputs:
        # Les paramètres ont changé, on clear les résultats affichés pour éviter toute confusion.
        # Les fichiers de cache sur disque ne sont pas supprimés.
        keys_to_clear = ['last_result', 'last_inference', 'last_shap', 'last_importance', 'last_sobol']
        for key in keys_to_clear:
            if key in st.session_state:
                del st.session_state[key]
        st.session_state.last_core_inputs = core_inputs

    # --- ACTIONS ---
    col1, col2 = st.columns(2)

    with col1:
        if st.button("Lancer Simulation Simple", width="stretch"):
            log_container = st.empty()
            with StreamlitLogRedirector(log_container):
                with st.spinner("Simulation en cours..."):
                    res = service.run_simulation(
                    station, target_year, target_month, active_terms,
                    params_df.to_dict('records'), 
                    solver_params, 
                    is_optimization=False
                )
                st.session_state.last_result = res
                st.rerun()

    with col2:
        if st.button("Lancer Optimisation", width="stretch", type="primary"):
            log_container = st.empty()
            with StreamlitLogRedirector(log_container):
                with st.spinner("Optimisation en cours..."):
                    res = service.run_simulation(
                    station, target_year, target_month, active_terms,
                    params_df.to_dict('records'), 
                    solver_params, 
                    is_optimization=True
                )
                st.session_state.last_result = res
                st.rerun()

    # --- RÉSULTATS ---
    render_results(service, station, target_year, target_month, month_name, active_terms)

with main_tab2:
    # On réutilise les paramètres définis dans le premier onglet
    render_analysis(service, station, target_year, target_month, month_name, active_terms, params_df, solver_params)
