
from data_treatment.main_loader import TimeSeries
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dataclasses import dataclass
from typing import Optional
import pandas as pd


def plot_timeseries(ts: TimeSeries, title: Optional[str] = None) -> None:
    """
    Génère un graphique interactif HTML (Plotly) optimisé pour l'analyse
    thermique du rail sur une longue période.
    """
    # Conversion préventive en Pandas Series pour une meilleure gestion des dates par Plotly
    dates = pd.to_datetime(ts.datetimes)

    # Création d'une figure avec 2 sous-graphiques (lignes) partageant l'axe X
    # Row 1: Températures (Axe Y1) + Solaire (Axe Y2 - Droite)
    # Row 2: Vent (Axe Y3) + Nébulosité (Axe Y4 - Droite)
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.6, 0.4], # Le graphique de température prend 60% de la place
        specs=[[{"secondary_y": True}], [{"secondary_y": True}]],
        subplot_titles=("Thermique & Ensoleillement", "Conditions Météo (Vent & Nébulosité)")
    )

    # --- PARTIE 1 : THERMIQUE & SOLAIRE ---

    # 1. Le Soleil (Area filled) - Mis en premier pour être en arrière-plan
    # On utilise une opacité faible pour ne pas masquer les courbes de température
    fig.add_trace(
        go.Scatter(
            x=dates, y=ts.solar,
            name="Solaire (W/m²)",
            mode='lines',
            line=dict(width=0),
            fill='tozeroy',
            fillcolor='rgba(255, 165, 0, 0.2)', # Orange transparent
            hoverinfo="x+y"
        ),
        row=1, col=1, secondary_y=True
    )

    # 2. T_air_C (Ligne pointillée ou fine)
    fig.add_trace(
        go.Scatter(
            x=dates, y=ts.T_air_C,
            name="T° Air",
            mode='lines',
            line=dict(color='cornflowerblue', width=1.5),
            hovertemplate='%{y:.1f}°C'
        ),
        row=1, col=1, secondary_y=False
    )

    # 3. T_rail_C (Ligne principale, plus épaisse)
    fig.add_trace(
        go.Scatter(
            x=dates, y=ts.T_rail_C,
            name="T° Rail",
            mode='lines',
            line=dict(color='firebrick', width=2),
            hovertemplate='%{y:.1f}°C'
        ),
        row=1, col=1, secondary_y=False
    )

    # --- PARTIE 2 : VENT & NÉBULOSITÉ ---

    # 4. Nébulosité (Barres ou Step line)
    # Souvent discrète, on la met en arrière plan du vent ou en ligne fine
    fig.add_trace(
        go.Scatter(
            x=dates, y=ts.neb,
            name="Nébulosité",
            mode='lines',
            line=dict(color='gray', width=1, dash='dot'),
            hoverinfo="x+y"
        ),
        row=2, col=1, secondary_y=True
    )

    # 5. Vent (Area ou Line)
    # En bleu cyan pour évoquer le refroidissement
    fig.add_trace(
        go.Scatter(
            x=dates, y=ts.wind,
            name="Vent (m/s)",
            mode='lines',
            fill='tozeroy',
            line=dict(color='teal', width=1),
            fillcolor='rgba(0, 128, 128, 0.1)',
            hovertemplate='%{y:.1f} m/s'
        ),
        row=2, col=1, secondary_y=False
    )

    # --- MISE EN PAGE (STYLING) ---
    
    # Titre global
    full_title = title if title else "Analyse Thermique Rail - Vue Mensuelle"
    
    fig.update_layout(
        title=dict(text=full_title, font=dict(size=20)),
        template="plotly_white", # Fond blanc propre type publication
        hovermode="x unified",   # Affiche toutes les valeurs au survol d'une date
        height=800,              # Hauteur confortable
        legend=dict(
            orientation="h",     # Légende horizontale
            yanchor="bottom", y=1.02,
            xanchor="right", x=1
        ),
        margin=dict(l=60, r=60, t=80, b=50)
    )

    # Configuration des axes Y
    # Row 1
    fig.update_yaxes(title_text="Température (°C)", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Solaire (W/m²)", row=1, col=1, secondary_y=True, showgrid=False)
    
    # Row 2
    fig.update_yaxes(title_text="Vent (m/s)", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Neb", row=2, col=1, secondary_y=True, showgrid=False, range=[0, max(ts.neb.max(), 8.5)])

    # Ajout d'un Range Slider pour naviguer facilement dans le mois
    fig.update_xaxes(
        rangeslider=dict(visible=True, thickness=0.05),
        row=2, col=1
    )

    # Affichage
    fig.show()

