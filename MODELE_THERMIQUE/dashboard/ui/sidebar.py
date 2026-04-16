import streamlit as st
from pathlib import Path


MONTH_TO_INT = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}


def _extract_available_years(station_name: str) -> list[int]:
    station_dir = Path(__file__).resolve().parents[2] / ".." / "DATA" / "time_series" / station_name
    station_dir = station_dir.resolve()
    if not station_dir.exists():
        return []

    years = set()
    for file_path in station_dir.glob(f"{station_name} *.dat"):
        stem_parts = file_path.stem.split()
        for part in stem_parts:
            if part.isdigit() and len(part) == 4:
                years.add(int(part))
                break
    return sorted(years)

def render_sidebar():
    """Rendu de la barre latérale et retour des paramètres configurés."""
    st.sidebar.title("Configuration")

    st.sidebar.header("Données")
    station = st.sidebar.selectbox("Station", ["Rennes", "Toulouse"])
    available_years = _extract_available_years(station)
    if not available_years:
        available_years = [2023]
    target_year = st.sidebar.selectbox("Année", available_years, index=len(available_years) - 1)
    month_name = st.sidebar.selectbox("Mois", list(MONTH_TO_INT.keys()), index=6)
    target_month = MONTH_TO_INT[month_name]

    st.sidebar.header("Modèle (Termes Actifs)")
    solar = st.sidebar.checkbox("Solaire", value=True)
    convection = st.sidebar.checkbox("Convection", value=True)
    radiation = st.sidebar.checkbox("Rayonnement", value=True)
    conduction = st.sidebar.checkbox("Conduction", value=True)
    latent = st.sidebar.checkbox("Chaleur Latente", value=False)

    active_terms = {
        "solar": solar,
        "convection": convection,
        "radiation": radiation,
        "conduction": conduction,
        "latent": latent
    }

    st.sidebar.header("Optimisation")
    solver_type_diff = st.sidebar.selectbox("Solveur Différentiel", ["euler", "rk4"])
    solver_type_opt = st.sidebar.selectbox("Stratégie Opti", ["hypercube", "genetic", "multi_start", "annealing"])
    max_iter = st.sidebar.number_input("Max Iter / Starts", value=20, min_value=1)
    n_size = st.sidebar.number_input("Taille Pop / Local Iter", value=5, min_value=1)

    solver_params = {
        "dt_solver": 60,
        "solver_type_differential_equation": solver_type_diff,
        "solver_type_optimization": solver_type_opt,
        "max_iter_optimization": max_iter,
        "N_size": n_size
    }

    return {
        "station": station,
        "month_name": month_name,
        "target_year": int(target_year),
        "target_month": int(target_month),
        "active_terms": active_terms,
        "solver_params": solver_params
    }
