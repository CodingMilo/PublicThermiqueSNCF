import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

def plot_sobol_indices_plotly(Si, names):
    """Barplot interactif des indices S1 et ST"""
    # Si['ST'] etc sont des listes maintenant (venant du JSON)
    st_indices = np.array(Si['ST'])
    s1_indices = np.array(Si['S1'])
    st_conf = np.array(Si['ST_conf'])
    s1_conf = np.array(Si['S1_conf'])
    
    order = np.argsort(st_indices)[::-1]
    
    names_sorted = [names[i] for i in order]
    s1_sorted = s1_indices[order]
    st_sorted = st_indices[order]
    s1_conf_sorted = s1_conf[order]
    st_conf_sorted = st_conf[order]

    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='S1 (Effet direct)',
        x=names_sorted,
        y=s1_sorted,
        error_y=dict(type='data', array=s1_conf_sorted)
    ))
    
    fig.add_trace(go.Bar(
        name='ST (Total + Interactions)',
        x=names_sorted,
        y=st_sorted,
        error_y=dict(type='data', array=st_conf_sorted)
    ))

    fig.update_layout(
        title='Analyse de Sobol - Importance Globale',
        yaxis_title='Indice de Sensibilité',
        barmode='group',
        legend=dict(x=0.8, y=1)
    )
    
    return fig

def plot_sobol_heatmap_plotly(Si, names):
    """Heatmap interactive des interactions S2"""
    if 'S2' not in Si:
        return None
        
    s2_matrix = np.array(Si['S2'])
    
    # Masquage de la partie inférieure et diagonale
    mask = np.tril(np.ones_like(s2_matrix, dtype=bool))
    s2_masked = np.copy(s2_matrix)
    s2_masked[mask] = 0 # Plotly heatmap doesn't handle NaN same as sns
    
    fig = px.imshow(
        s2_masked,
        labels=dict(x="Paramètre", y="Paramètre", color="Indice S2"),
        x=names,
        y=names,
        color_continuous_scale='Viridis',
        title="Interactions du Second Ordre (S2)"
    )
    
    return fig

def plot_importance_plotly(df_results):
    """Barplot interactif des Importances de Permutation"""
    df = pd.DataFrame(df_results)
    df = df.sort_values(by="Importance", ascending=True)
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df['Importance'],
        y=df['Parametre'],
        orientation='h',
        error_x=dict(type='data', array=df['Std']),
        marker_color='teal'
    ))
    
    fig.update_layout(
        title='Analyse de Sensibilité - Importance par Permutation',
        xaxis_title='Diminution moyenne de la précision',
        yaxis_title='Paramètre'
    )
    
    return fig
