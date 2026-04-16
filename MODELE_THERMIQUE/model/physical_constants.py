# Masse linéique (kg)
M_KG = 60.21

# Périmètre

HEIGHT = 0.172 # hauteur de 17.2 cm
BASE = 0.150   # (base de 15 cm)

# Géométrie et Surfaces (m²)
S_TOT = 2*(BASE+HEIGHT)*1       # Aire de surface totale du rail (m²/m)
S_GROUND = BASE*1     # Surface en contact avec le sol 

# Surface exposée à l'air libre (Convection/Radiation)
S_AIR = S_TOT - S_GROUND 

# Surface effective exposée au soleil (Approximation)
# Au zénith, la surface exposée au soleil est la base. Pour un soleil rasant, c'est la hauteur.
# Le facteur alpha pourra compenser un défaut dans cette constante.
S_SOL = (HEIGHT + BASE) / 2.0

# Constantes Thermodynamiques
C_J_PER_KG_K = 473.0      # Capacité thermique massique de l'acier (J/kg.K)
SIGMA = 5.67e-8           # Constante de Stefan-Boltzmann (W/m².K⁴)
T_REF_K = 273.15          # Zéro absolu pour conversion °C/K


# ---------------------------
# COEFFICIENTS DÉRIVÉS (CONSTANTES DU MODÈLE)
# ---------------------------

# Capacité thermique totale du tronçon (J/K)
MC_CAPACITY = M_KG * C_J_PER_KG_K

# Facteurs pré-calculés pour l'équation de chaleur (en s⁻¹ ou équivalent selon usage)
K_CONV_BASE = S_AIR / MC_CAPACITY
K_RAD_BASE  = (S_AIR * SIGMA) / MC_CAPACITY
K_SOL_BASE  = S_SOL / MC_CAPACITY
K_COND_BASE = S_GROUND / MC_CAPACITY
