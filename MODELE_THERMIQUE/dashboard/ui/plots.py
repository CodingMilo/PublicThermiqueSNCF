import plotly.graph_objects as go
import pandas as pd
import numpy as np

def plot_simulation_results(data: pd.DataFrame, t_sim: list, title: str):
    """Génère un graphique interactif Plotly pour comparer réel et simulé."""
    
    fig = go.Figure()

    # Flux Solaire (arrière-plan)
    if 'solar' in data.columns and 'T_air_C' in data.columns:
        # On définit une baseline par jour : la température de l'air au début de la journée
        # Cela permet au flux solaire de "coller" au niveau de température ambiante
        daily_baseline = data.groupby(data.index.date)['T_air_C'].transform('first')
        
        # Calibrage : on scale l'amplitude du solaire pour qu'il soit visuellement cohérent avec les pics
        max_temp = max(data['T_rail_C'].max() if 'T_rail_C' in data.columns else 0, 
                       data['T_air_C'].max() if 'T_air_C' in data.columns else 0,
                       max(t_sim))
        min_temp = min(data['T_rail_C'].min() if 'T_rail_C' in data.columns else 50, 
                       data['T_air_C'].min() if 'T_air_C' in data.columns else 50,
                       min(t_sim))
        
        max_solar = data['solar'].max()
        
        if max_solar > 0:
            # On calcule l'échelle pour que le pic solaire + baseline ne dépasse pas trop le max_temp
            # On veut : daily_baseline + solar * scale ≈ max_temp
            # On prend une moyenne de la baseline pour l'échelle globale
            scale = (max_temp - daily_baseline.mean()) / max_solar
            solar_top = daily_baseline + data['solar'] * scale
            
            # Baseline invisible pour le remplissage
            fig.add_trace(go.Scatter(
                x=data.index,
                y=daily_baseline,
                showlegend=False,
                line=dict(width=0),
                hoverinfo='skip'
            ))

            fig.add_trace(go.Scatter(
                x=data.index,
                y=solar_top,
                name="Indicateur Solaire",
                fill='tonexty',
                line=dict(color='rgba(255, 165, 0, 0.2)', width=0.5),
                fillcolor='rgba(255, 165, 0, 0.15)',
                hoverinfo='skip'
            ))

    # Température de l'Air
    if 'T_air_C' in data.columns:
        fig.add_trace(go.Scatter(
            x=data.index,
            y=data['T_air_C'],
            name="T_air (°C)",
            line=dict(color='green', width=1, dash='dash')
        ))

    # Température Réelle
    if 'T_rail_C' in data.columns:
        fig.add_trace(go.Scatter(
            x=data.index,
            y=data['T_rail_C'],
            name="T_rail Réel",
            line=dict(color='blue', width=2)
        ))

    # Température Simulée
    fig.add_trace(go.Scatter(
        x=data.index,
        y=t_sim,
        name="T_rail Simulé",
        line=dict(color='red', width=2)
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Temps",
        yaxis_title="Température (°C)",
        legend=dict(x=0, y=1, bgcolor='rgba(255,255,255,0.5)'),
        margin=dict(l=20, r=20, t=40, b=20),
        hovermode="x unified"
    )
    
    return fig

def plot_residuals(data: pd.DataFrame, t_sim: list):
    """Génère un graphique des résidus."""
    if 'T_rail_C' not in data.columns:
        return None
        
    residuals = data['T_rail_C'] - np.array(t_sim)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=data.index,
        y=residuals,
        name="Résidus (Réel - Simulé)",
        line=dict(color='purple', width=1)
    ))
    
    fig.add_hline(y=0, line_dash="dash", line_color="black")

    fig.update_layout(
        title="Résidus de la simulation",
        xaxis_title="Temps",
        yaxis_title="Erreur (°C)",
        margin=dict(l=20, r=20, t=40, b=20)
    )
    
    return fig
