import streamlit as st
import pandas as pd
import numpy as np
from dashboard.ui.plots import plot_simulation_results, plot_residuals

def render_results(service, station, target_year, target_month, month_name, active_terms):
    """Affiche les résultats de la dernière simulation/optimisation."""
    if 'last_result' not in st.session_state:
        return

    res = st.session_state.last_result
    out = res['output']
    cfg = res['config']
    
    st.divider()
    
    # Métriques
    m1, m2, m3 = st.columns(3)
    m1.metric("RMSE", f"{out['rmse']:.4f} °C")
    m2.metric("Temps de calcul", f"{out['execution_time']:.2f} s")
    m3.metric("Type", "Optimisation" if cfg['is_optimization'] else "Simulation")
    
    # Données pour visualisation
    ts = service.get_data(station, target_year, target_month)
    
    # Conversion en DataFrame pour faciliter le filtrage et plotting
    df = pd.DataFrame({
        "T_rail_C": ts.T_rail_C,
        "T_air_C": ts.T_air_C,
        "solar": ts.solar,
        "datetimes": pd.to_datetime(ts.datetimes)
    })
    df.set_index("datetimes", inplace=True)
    
    st.subheader("Visualisation")
        
    start_date, end_date = st.select_slider(
        "Sélectionnez une plage temporelle",
        options=df.index,
        value=(df.index[0], df.index[-1])
    )
    
    mask = (df.index >= start_date) & (df.index <= end_date)
    filtered_df = df.loc[mask]
    
    # Filtrage de t_sim
    indices = np.where(mask)[0]
    filtered_t_sim = [out['t_sim'][i] for i in indices]
    
    tab1, tab2 = st.tabs(["Températures", "Résidus"])
    
    with tab1:
        fig_temp = plot_simulation_results(filtered_df, filtered_t_sim, f"Comparaison - {station} ({month_name} {target_year})")
        st.plotly_chart(fig_temp, width="stretch")
        
    with tab2:
        fig_res = plot_residuals(filtered_df, filtered_t_sim)
        if fig_res:
            st.plotly_chart(fig_res, width="stretch")
        else:
            st.warning("Données réelles non disponibles pour calculer les résidus.")

    # Affichage des paramètres optimisés si disponible
    if cfg['is_optimization'] and out['best_params']:
        with st.expander("Voir les paramètres optimisés"):
            best_df = pd.DataFrame(out['best_params'])
            # On ne garde que les paramètres utiles
            needed_params = service.get_params_for_terms(active_terms)
            best_df = best_df[best_df['name'].isin(needed_params)]
            
            # Pour coller au tableau d'édition, on peut rajouter les colonnes min/max de la config originale
            config_params = pd.DataFrame(cfg['parameters'])
            best_df = best_df.merge(config_params[['name', 'min', 'max', 'is_fixed']], on='name')
            
            # Réordonner
            best_df = best_df[['name', 'min', 'value', 'max', 'is_fixed']]
            
            st.table(best_df)
