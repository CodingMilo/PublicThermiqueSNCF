import numpy as np
from numba import njit
from typing import NamedTuple

from model.individual_terms import *

class ActiveTerms(NamedTuple) :
    solar: bool
    convection: bool
    radiation: bool
    conduction: bool
    latent: bool


@njit(fastmath=True)
def temperature_derivative_universal(
    T_rail_K: float,
    inputs: np.ndarray,   # [T_air, Solar, Wind, Neb, Hum, T_ground]
    params: np.ndarray,   # Le vecteur complet des paramètres
    idx: NamedTuple,      # Le mapping des indices
    model: ActiveTerms   # ActiveTerms (booleans)
) -> float:
    
    # --- Check de sécurité ---
    if T_rail_K < 200.0 or T_rail_K > 400.0 or not np.isfinite(T_rail_K):
        return 0.0

    # --- Extraction des Inputs (Une seule fois ici) ---
    Ta_K = inputs[0]
    Solar_W_m2 = inputs[1]
    Wind_m_s = inputs[2]
    Neb_frac = inputs[3]
    Hum_frac = inputs[4]
    T_ground_K = inputs[5]

    total_derivative = 0.0

    # --- Sommation conditionnelle des termes ---
    
    if model.solar:
        # Extraction params spécifiques
        alpha = params[idx.alpha_rail]
        total_derivative += term_solar(alpha, Solar_W_m2)

    if model.convection:
        a = params[idx.a_conv]
        b = params[idx.b_conv]
        n = params[idx.n_conv]
        total_derivative += term_convection(T_rail_K, Ta_K, Wind_m_s, a, b, n)

    if model.radiation:
        eps = params[idx.epsilon_rail]
        svf = params[idx.sky_view_factor]
        p1 = params[idx.sky_p1]
        p2 = params[idx.sky_p2]
        total_derivative += term_radiation(T_rail_K, Ta_K, Neb_frac, eps, svf, p1, p2)

    if model.conduction:
        k_g = params[idx.k_ground]
        total_derivative += term_conduction(T_rail_K, T_ground_K, k_g)

    if model.latent:
        # Note: le terme latent a besoin des params de convection + beta_wet
        a = params[idx.a_conv]
        b = params[idx.b_conv]
        n = params[idx.n_conv]
        beta = params[idx.beta_wet]
        total_derivative += term_latent(T_rail_K, Ta_K, Hum_frac, Wind_m_s, a, b, n, beta)

    return total_derivative