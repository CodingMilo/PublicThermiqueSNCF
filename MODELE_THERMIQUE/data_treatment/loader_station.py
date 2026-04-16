
import numpy as np
import pandas as pd
from pathlib import Path
from data_treatment import utils
from dataclasses import dataclass


MAPPING_STATION_FILE = {
    "datetimes": {
        "col_name": "TIMESTAMP", 
        "type": str
    },
    "T_rail_C_1": {
        "col_name": "Tp_Rail_1_Avg", 
        "type": float
    },
    "T_rail_C_2": {
        "col_name": "Tp_Rail_2_Avg", 
        "type": float
    },
    "T_air_C": {
        "col_name": "Ambiante_Avg", 
        "type": float
    },
}


@dataclass
class StationData:
    T_air_C: np.ndarray
    T_rail_C: np.ndarray
    datetimes : np.ndarray
    time_step_minutes: int

    def slice_by_mask(self, mask: np.ndarray) -> "StationData":
        return StationData(
            T_air_C = self.T_air_C[mask],
            T_rail_C = self.T_rail_C[mask],
            datetimes=self.datetimes[mask],
            time_step_minutes=self.time_step_minutes,
        )

def clean_data_station(data_path: Path, target_year: int, target_month: int) -> StationData:
    header = utils.get_file_header(data_path, delimiter=",", line_index=1)
    selected_columns = [params["col_name"] for params in MAPPING_STATION_FILE.values()]

    df = pd.read_csv(
        data_path,
        skiprows=4,
        header=None,
        names=header,
        usecols=selected_columns,
        dtype=str,
    )

    df["TIMESTAMP"] = pd.to_datetime(df["TIMESTAMP"], format="%Y-%m-%d %H:%M:%S", errors="coerce")

    for col in ["Tp_Rail_1_Avg", "Tp_Rail_2_Avg", "Ambiante_Avg"]:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", "."), errors="coerce")

    whole_T_air_C = df["Ambiante_Avg"].to_numpy(dtype=float)
    whole_T_rail_C = utils.compute_mean_arrays(
        df["Tp_Rail_1_Avg"].to_numpy(dtype=float),
        df["Tp_Rail_2_Avg"].to_numpy(dtype=float),
    )
    whole_datetimes = df["TIMESTAMP"].to_numpy()

    whole_clean_station = StationData(
        T_air_C=whole_T_air_C, 
        T_rail_C=whole_T_rail_C, 
        datetimes=whole_datetimes, 
        time_step_minutes=10
    )

    cropped_clean_station = utils.slice_month(whole_clean_station, target_year, target_month)

    return cropped_clean_station

def check_data_station_is_perfect():
    return
