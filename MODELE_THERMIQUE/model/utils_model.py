import numpy as np
from numba import njit
from collections import namedtuple
from typing import NamedTuple

def create_index_map(param_names: list) -> NamedTuple:
    # Numba exige que tous les attributs references existent au moment du typage,
    # meme si certains termes sont inactifs a l'execution.
    all_known_params = [
        "a_conv",
        "b_conv",
        "alpha_rail",
        "epsilon_rail",
        "n_conv",
        "sky_view_factor",
        "sky_p1",
        "sky_p2",
        "neb_factor",
        "k_ground",
        "hour_lag",
        "hour_tau",
        "beta_wet",
    ]
    ordered_param_names = list(param_names) + [p for p in all_known_params if p not in param_names]
    valid_names = [param_name.replace(" ", "_") for param_name in ordered_param_names]
    index_map = namedtuple("ParamIdx", valid_names)
    return index_map(*range(len(valid_names)))


@njit(fastmath=True)
def get_interpolated_inputs(idx_t, frac, arrays):
    n=len(arrays)
    res = np.empty(n, dtype=np.float64)
    for k in range(n):
        arr = arrays[k]
        res[k] = arr[idx_t] + frac * (arr[idx_t+1] - arr[idx_t])
    return res
