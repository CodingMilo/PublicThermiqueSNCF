import numpy as np
from numba import njit
from typing import NamedTuple, Tuple, Callable
from model.thermal_model import temperature_derivative_universal, ActiveTerms
from model.utils_model import get_interpolated_inputs
from model.individual_terms import compute_ground_temperature

@njit(fastmath=True)
def run_simulation_engine(
    T0_rail: float,
    meteo_data: Tuple[np.ndarray, ...], # (T_air, Solar, Wind, Neb, Hum)
    params: np.ndarray,
    idx_map: NamedTuple,                # On passe le map ici
    dt_data: float,
    dt_solver: float,
    solver_type: int,                    # 0=Euler, 1=RK4 (int est plus rapide que str en Numba)
    model : ActiveTerms,
    hour_lag_idx: int = -1,
    hour_tau_idx: int = -1,
    derivative : Callable = temperature_derivative_universal,
    interpolated_inputs : Callable = get_interpolated_inputs
) -> np.ndarray:
    
    n_points = len(meteo_data[0])
    T_res = np.empty(n_points, dtype=np.float64)
    T_res[0] = T0_rail
    current_T = T0_rail
    
    sub_steps = int(dt_data / dt_solver)
    step_frac = 1.0 / sub_steps 
    rk_factor = dt_solver / 6.0

    if (hour_lag_idx >= 0) and (hour_tau_idx >= 0):
        hour_lag = params[hour_lag_idx]
        hour_tau = params[hour_tau_idx]
        T_ground = compute_ground_temperature(meteo_data[0], hour_lag, hour_tau, dt_data)
    else:
        # Fallback: si les paramètres sol sont absents, on n'applique pas d'inertie/retard.
        T_ground = meteo_data[0]

    meteo_data = meteo_data + (T_ground,)

    for i in range(n_points - 1):
        for j in range(sub_steps):
            frac = j * step_frac
            
            # Euler
            if solver_type == 0:
                inputs = interpolated_inputs(i, frac, meteo_data)
                deriv = derivative(current_T, inputs, params, idx_map, model)
                current_T += deriv * dt_solver
    
            # RK4
            else:
                inputs_k1 = interpolated_inputs(i, frac, meteo_data)
                k1 = derivative(current_T, inputs_k1, params, idx_map, model)
                
                inputs_half = interpolated_inputs(i, frac + 0.5*step_frac, meteo_data)
                k2 = derivative(current_T + k1*0.5*dt_solver, inputs_half, params, idx_map, model)
                k3 = derivative(current_T + k2*0.5*dt_solver, inputs_half, params, idx_map, model)
                
                inputs_end = interpolated_inputs(i, frac + 1.0*step_frac, meteo_data)
                k4 = derivative(current_T + k3*dt_solver, inputs_end, params, idx_map, model)
                
                current_T += (k1 + 2*k2 + 2*k3 + k4) * rk_factor
        
            if not np.isfinite(current_T) or (current_T > 400) or (current_T < 200):
                    T_res[:] = np.nan
                    return T_res
        
        T_res[i+1] = current_T
        
    return T_res