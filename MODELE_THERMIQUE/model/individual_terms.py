import numpy as np
from numba import njit
import model.physical_constants as PC


@njit(cache=True)
def compute_ground_temperature(
    T_air: np.ndarray, 
    hours_lag: float, 
    hours_tau: float, 
    dt_data_sec: float
) -> np.ndarray:
    """
    Calcule la température du sol via un filtre exponentiel (physique du 1er ordre)
    suivi d'un retard pur (transport).
    
    Paramètres:
    - hours_tau : Constante de temps thermique (inertie)
    - hours_lag : Temps de propagation à la profondeur z.
    """
    n = len(T_air)
    
    # 1. Calcul du coefficient de lissage alpha pour l'EMA
    
    tau_sec = max(1.0, hours_tau * 3600.0) # Évite la division par zéro
    alpha = 1.0 - np.exp(-dt_data_sec / tau_sec)

    # 2. Application du filtre exponentiel (Mémoire thermique)
    T_inertia = np.empty(n, dtype=np.float64)
    
    # Initialisation : on suppose l'équilibre au premier pas de temps
    # ou on pourrait prendre une moyenne des premiers points si disponible.
    current_temp = T_air[0] 
    T_inertia[0] = current_temp
    
    for i in range(1, n):
        current_temp = (alpha * T_air[i]) + ((1.0 - alpha) * current_temp)
        T_inertia[i] = current_temp
    # 3. Application du Lag (Propagation en profondeur)
    steps_lag = int(max(0.0, (hours_lag * 3600.0) / dt_data_sec))
    T_ground = np.empty(n, dtype=np.float64)

    for i in range(n):
        idx_delayed = i - steps_lag
        if idx_delayed < 0:
            idx_delayed = 0
        T_ground[i] = T_inertia[idx_delayed]

    return T_ground


@njit(fastmath=True)
def term_solar(alpha_rail: float, Solar_W_m2: float) -> float:
    """
    Calcule l'apport solaire.
    """
    # Terme Solaire
    return PC.K_SOL_BASE * alpha_rail * Solar_W_m2


@njit(fastmath=True)
def term_convection(T_rail_K: float, T_air_K: float, Wind_m_s: float, 
                    a_conv: float, b_conv: float, n_conv: float) -> float:
    """
    Calcule l'échange convectif (refroidissement ou réchauffement par l'air).
    """
    # Terme Convection Généralisé
    # Formule : h = a + b * V^n
    # Si n_conv = 1.0, on retrouve le modèle linéaire
    h_conv = a_conv + b_conv * (Wind_m_s ** n_conv)
    
    return - (PC.K_CONV_BASE * h_conv) * (T_rail_K - T_air_K)


@njit(fastmath=True)
def term_radiation(T_rail_K: float, T_air_K: float, Neb_frac: float,
                   epsilon_rail: float, sky_view: float, 
                   sky_p1: float, sky_p2: float) -> float:
    """
    Calcule le bilan radiatif (Rail <-> Ciel et Rail <-> Environnement).
    """
    # Terme Rayonnement Universel
    # Modèle Swinbank Généralisé : eps_clear = p1 * T^p2
    # Classique Swinbank : p1=9.365e-6, p2=2.0
    eps_clear_sky = sky_p1 * (T_air_K ** sky_p2)
    
    eps_cloud = 1.0
    # Impact de la nébulosité pondéré par neb_factor
    # Si neb_factor = 0, la nébulosité est ignorée. Si 1, modèle standard.
    # On suppose eps_clouds = 1 (corps noir quasi parfait)
    global_eps_sky = (1.0 - Neb_frac) * eps_clear_sky + \
                     Neb_frac * eps_cloud
    
    # Prise en compte du facteur de vue (Sky View Factor)
    # SVF * (Echange Ciel) + (1-SVF) * (Echange Environnement/Sol à temp ambiante)
    # Note: On peut simplifier T_env = T_air pour la partie (1-SVF)
    phi_net = sky_view * (global_eps_sky * T_air_K**4 - T_rail_K**4) + \
              (1.0 - sky_view) * (T_air_K**4 - T_rail_K**4)
              
    return (PC.K_RAD_BASE * epsilon_rail) * phi_net


@njit(fastmath=True)
def term_conduction(T_rail_K: float, T_ground_K: float, k_ground: float) -> float:
    """
    Calcule la conduction thermique vers le sol (traverses/ballast).
    """
    # Terme Conduction Sol
    # Simple loi de conduction vers la température du sol pré-calculée (avec inertie)
    # Si k_ground -> 0, ce terme disparait.
    return - PC.K_COND_BASE * k_ground * (T_rail_K - T_ground_K)


@njit(fastmath=True)
def term_latent(T_rail_K: float, T_air_K: float, Hum_frac: float, Wind_m_s: float,
                a_conv: float, b_conv: float, n_conv: float, beta_wet: float) -> float:
    """
    Calcule les échanges de chaleur latente (évaporation/condensation).
    """
    # Terme Chaleur Latente (Évaporation/Condensation)
    # Formule de Magnus pour P_sat (en Celsius)
    T_air_C = T_air_K - 273.15
    T_rail_C = T_rail_K - 273.15
    
    # Pression vapeur saturante (hPa)
    p_sat_air = 6.112 * np.exp((17.62 * T_air_C) / (243.12 + T_air_C))
    p_sat_rail = 6.112 * np.exp((17.62 * T_rail_C) / (243.12 + T_rail_C))
    
    # Pression vapeur réelle
    p_vap_air = p_sat_air * Hum_frac
    delta_p = (p_vap_air - p_sat_rail)
    
    # Recalcul de h_conv localement pour ce terme (ou on pourrait le passer en argument si déjà calculé)
    h_conv = a_conv + b_conv * (Wind_m_s ** n_conv)

    # Formule simplifiée type Lewis : Flux ~ h_conv * (P_vap - P_sat_surface)
    # Si le rail est sec, beta_wet devrait être 0. Ici on laisse l'opti décider d'une valeur moyenne.
    return (PC.K_CONV_BASE * h_conv) * beta_wet * np.maximum(0.0, delta_p)

