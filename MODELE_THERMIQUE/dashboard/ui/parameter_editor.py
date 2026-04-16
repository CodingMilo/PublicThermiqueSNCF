import streamlit as st
import pandas as pd

def render_parameter_editor(service, active_terms):
    """Gère l'affichage et l'édition des paramètres."""
    if 'params_df' not in st.session_state:
        st.session_state.params_df = pd.DataFrame(service.get_default_params())

    # Filtrage des paramètres selon les termes actifs
    needed_params_names = service.get_params_for_terms(active_terms)
    display_params = st.session_state.params_df[st.session_state.params_df['name'].isin(needed_params_names)]

    st.subheader("Réglage des Paramètres")
    
    edited_df = st.data_editor(
        display_params,
        column_config={
            "name": st.column_config.TextColumn("Nom", disabled=True),
            "min": st.column_config.NumberColumn("Min"),
            "value": st.column_config.NumberColumn("Valeur Actuelle"),
            "max": st.column_config.NumberColumn("Max"),
            "is_fixed": st.column_config.CheckboxColumn("Fixé ?"),
        },
        hide_index=True,
        width="stretch"
    )

    # Mise à jour du state global avec les modifications
    if not edited_df.equals(display_params):
        for _, row in edited_df.iterrows():
            idx = st.session_state.params_df[st.session_state.params_df['name'] == row['name']].index
            st.session_state.params_df.loc[idx, ['min', 'value', 'max', 'is_fixed']] = [row['min'], row['value'], row['max'], row['is_fixed']]
    
    return st.session_state.params_df
