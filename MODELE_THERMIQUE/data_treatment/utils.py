import numpy as np
from pathlib import Path
from typing import List
import pandas as pd
import numpy.typing as npt

def get_file_header(file_path: Path, delimiter: str = ";", line_index: int = 1) -> List[str]:
    with file_path.open("r", encoding="utf-8") as f:
        for _ in range(line_index):
            f.readline()
        header_line = f.readline()
    return header_line.strip().split(delimiter)


def compute_mean_arrays(arr1: np.ndarray, arr2: np.ndarray) -> np.ndarray:
    return (arr1 + arr2) / 2.0

def convert_J_CM2_TO_W_M2(val: float) -> float:
    FACTOR_J_CM2_TO_W_M2 = 10000.0 / 3600.0
    return val* FACTOR_J_CM2_TO_W_M2
    
def interpolate_nan_to_values(values: np.ndarray) -> np.ndarray:
    series = pd.Series(values, dtype="float64")
    if series.isna().all():
        return np.zeros_like(values, dtype=float)
    return series.interpolate(method="linear", limit_direction="both").to_numpy()


def expand_hourly_values_to_10min(hourly_flat: np.ndarray) -> np.ndarray:

    n_hours_total = hourly_flat.size
    n_10min_total = n_hours_total * 6
    hourly_values = hourly_flat.astype(float)

    series_hourly = pd.Series(hourly_values, index=np.arange(n_hours_total) * 6)
    values_10min = (
        series_hourly
        .reindex(np.arange(n_10min_total))
        .interpolate(method="index")
        .ffill()
        .bfill()
        .to_numpy()
    )

    return values_10min

def expand_hourly_dates_to_10min(hourly_flat: np.ndarray) -> np.ndarray:

    start_datetime = hourly_flat[0]
    n_steps_10min = len(hourly_flat)*6
    datetimes_10min = start_datetime + np.arange(n_steps_10min) * np.timedelta64(10, "m")

    return datetimes_10min

def build_month_mask(times: npt.NDArray[np.datetime64], target_year: int, target_month: int) -> npt.NDArray:
    times_pd = pd.to_datetime(times)
    # On filtre rigoureusement sur l'année ET le mois
    month_mask = (times_pd.year == target_year) & (times_pd.month == target_month)
    return month_mask

def slice_month(obj, target_year: int, target_month: int):
    mask = build_month_mask(obj.datetimes, target_year, target_month)
    if not mask.any():
        raise ValueError(f"Aucune donnée trouvée pour {target_month:02d}/{target_year} après découpage.")
    sliced_obj = obj.slice_by_mask(mask)
    return sliced_obj