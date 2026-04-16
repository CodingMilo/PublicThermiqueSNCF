import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from data_treatment.main_loader import TimeSeries
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Optional
import pandas as pd



import numpy as np

def compute_rmse(arr1: np.ndarray, arr2: np.ndarray, penalty: float = 1e9) -> float:
    """
    Calcule le RMSE en ignorant les NaNs.
    Si après filtrage il ne reste aucune donnée valide, retourne 'penalty'.
    """
    mask = np.isfinite(arr1) & np.isfinite(arr2)
    if not np.any(mask):
        return penalty
    valid_arr1 = arr1[mask]
    valid_arr2 = arr2[mask]
    mse = np.mean((valid_arr1 - valid_arr2)**2)
    rmse = np.sqrt(mse)
    return rmse


def plot_real_vs_simulated_grid(
    ts: TimeSeries,
    T_sim: np.ndarray,
    title_suffix: str = ""
):
    """
    Génère une grille de graphiques jour par jour.
    """
    
    dates_only = ts.datetimes.astype('datetime64[D]')
    unique_days = np.unique(dates_only)
    nb_days = len(unique_days)
    
    nb_cols = 4
    nb_rows = int(np.ceil(nb_days / nb_cols))
    
    fig, axes = plt.subplots(nb_rows, nb_cols, figsize=(nb_cols * 3.5, nb_rows * 2.5), constrained_layout=True)
    axes_flat = axes.flatten() if nb_days > 1 else [axes]
    
    rmse_global = compute_rmse(T_sim,ts.T_rail_C)

    for i, day in enumerate(unique_days):
        ax = axes_flat[i]
        
        # Masque pour extraire uniquement ce jour
        mask = (dates_only == day)
        
        # Extraction des sous-sets
        times_day = ts.datetimes[mask]
        obs_day = ts.T_rail_C[mask]
        sim_day = T_sim[mask]
        air_day = ts.T_air_C[mask]
        solar_day = ts.solar[mask]
        
        # Calcul erreur locale
        rmse_day = compute_rmse(sim_day, obs_day)
        
        # Plot
        ax.plot(times_day, obs_day, color='black', alpha=0.6, lw=1.5, label='Mesure')
        ax.plot(times_day, sim_day, color='red', ls='--', lw=1.5, label='Sim')
        ax.plot(times_day, air_day, color='blue', alpha=0.2, label='Air')
        
        # Titre et formatting
        date_str = str(day).split('T')[0] # Garder YYYY-MM-DD
        ax.set_title(f"{date_str} (RMSE={rmse_day:.1f})", fontsize=9)
        
        # Formatting des dates x-axis (Heure uniquement)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Hh'))
        
        # Solaire en background (Axe secondaire)
        ax2 = ax.twinx()
        ax2.fill_between(times_day, 0, solar_day, color='orange', alpha=0.15)
        ax2.set_yticks([]) # Cacher l'échelle
        
        ax.grid(True, alpha=0.3)
        
        if i == 0:
            ax.legend(fontsize='x-small', loc='upper left')

    # Masquer les axes vides restants
    for j in range(nb_days, len(axes_flat)):
        axes_flat[j].set_visible(False)
        
    # Titre Global
    fig.suptitle(f"{title_suffix}\nGlobal RMSE: {rmse_global:.2f}))", fontsize=11)
    
    plt.show()

    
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

