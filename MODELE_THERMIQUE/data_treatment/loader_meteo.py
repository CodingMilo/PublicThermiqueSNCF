import numpy as np
import pandas as pd
from typing import Tuple
from pathlib import Path
from data_treatment import config as cfg
from dataclasses import dataclass
from data_treatment import utils
import warnings

import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

METEO_VAR_CONFIG = {
    "date": {
        "col_name": "DATE",
        "type": str
    },
    "wind": {
        "col_name": "FF",
        "type": float
    },
    "solar": {
        "col_name": "GLO",
        "type": float
    },
    "neb": {
        "col_name": "N",
        "type": float
    },
    "layer_N1": { "col_name": "N1", "type": float },
    "layer_N2": { "col_name": "N2", "type": float },
    "layer_N3": { "col_name": "N3", "type": float },
    "layer_N4": { "col_name": "N4", "type": float},

    "humidity": {
        "col_name": "U",   
        "type": float
    }
}

@dataclass
class raw_nebulosity_data:
    neb: np.ndarray
    neb_layer_1: np.ndarray
    neb_layer_2: np.ndarray
    neb_layer_3: np.ndarray
    neb_layer_4: np.ndarray

    def get_max_of_layers(self) -> np.ndarray:

        layers_matrix = np.column_stack([
            self.neb_layer_1,
            self.neb_layer_2,
            self.neb_layer_3,
            self.neb_layer_4
        ]).astype(float)

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", r"All-NaN (slice|axis) encountered"
            )
            return np.nanmax(layers_matrix, axis=1)
    
    def get_mean_of_layers(self) -> np.ndarray:
        layers_matrix = np.column_stack([
            self.neb_layer_1,
            self.neb_layer_2,
            self.neb_layer_3,
            self.neb_layer_4
        ]).astype(float)

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", r"Mean of empty slice"
            )
            return np.nanmean(layers_matrix, axis=1)


@dataclass
class MeteoData:
    wind: np.ndarray
    solar: np.ndarray
    neb: np.ndarray
    humidity: np.ndarray
    datetimes : np.ndarray
    time_step_minutes: int

    def slice_by_mask(self, mask: np.ndarray) -> "MeteoData":
        return MeteoData(
            wind=self.wind[mask],
            solar=self.solar[mask],
            neb=self.neb[mask],
            humidity=self.humidity[mask],
            datetimes=self.datetimes[mask],
            time_step_minutes=self.time_step_minutes,
        )
    
    def interpolate_nan(self) -> "MeteoData":
        return MeteoData(
            wind = utils.interpolate_nan_to_values(self.wind),
            solar = utils.interpolate_nan_to_values(self.solar),
            neb = utils.interpolate_nan_to_values(self.neb),
            humidity = utils.interpolate_nan_to_values(self.humidity),
            datetimes = self.datetimes,
            time_step_minutes=self.time_step_minutes,
        )
    
    def expand_hour_to_10min(self) -> "MeteoData":
        if not self.time_step_minutes==60 :
            raise ValueError("Le pas de temps doit être de 60 minutes.")
        return MeteoData(
            wind = utils.expand_hourly_values_to_10min(self.wind),
            solar = utils.expand_hourly_values_to_10min(self.solar),
            neb = utils.expand_hourly_values_to_10min(self.neb),
            humidity = utils.expand_hourly_values_to_10min(self.humidity),
            datetimes = utils.expand_hourly_dates_to_10min(self.datetimes),
            time_step_minutes=10,
        )
    

def normalise_nebulosity(neb_octas: np.ndarray) -> np.ndarray:
    normalized_neb = neb_octas / 8.0
    normalized_neb = np.clip(normalized_neb, 0.0, 1.0)
    normalized_neb[neb_octas >= 9.0] = 1.0 
    return normalized_neb

def normalise_humidity(humidity: np.ndarray) -> np.ndarray:
    normalized_humidity = humidity / 100.0
    return normalized_humidity

def fix_nebulosity(raw_nebulosity: raw_nebulosity_data) -> np.ndarray:

    neb_vals = raw_nebulosity.neb.astype(float).copy()

    max_layers = raw_nebulosity.get_mean_of_layers()

    mask_missing_neb = np.isnan(neb_vals)
    mask_neb_can_be_patched = mask_missing_neb & (~np.isnan(max_layers))
    
    neb_vals[mask_neb_can_be_patched] = max_layers[mask_neb_can_be_patched]
    neb_hourly = normalise_nebulosity(neb_vals)

    return neb_hourly




def get_data_meteo(csv_path: Path) -> MeteoData:
    selected_columns = [params["col_name"] for params in METEO_VAR_CONFIG.values()]
    df = pd.read_csv(
        csv_path,
        header=0,
        delimiter=";",
        usecols=selected_columns,
        dtype=str,
    )

    datetimes_flat_hourly = pd.to_datetime(df["DATE"], format="%Y%m%d%H", errors="coerce").to_numpy()

    wind_flat_hourly = pd.to_numeric(df["FF"].astype(str).str.replace(",", "."), errors="coerce").to_numpy()

    solar_flat_J_CM2 = pd.to_numeric(df["GLO"].astype(str).str.replace(",", "."), errors="coerce").to_numpy()
    solar_flat_hourly_W_M2 = utils.convert_J_CM2_TO_W_M2(solar_flat_J_CM2)

    neb_data = raw_nebulosity_data(
        neb=pd.to_numeric(df["N"].astype(str).str.replace(",", "."), errors="coerce").to_numpy(),
        neb_layer_1=pd.to_numeric(df["N1"].astype(str).str.replace(",", "."), errors="coerce").to_numpy(),
        neb_layer_2=pd.to_numeric(df["N2"].astype(str).str.replace(",", "."), errors="coerce").to_numpy(),
        neb_layer_3=pd.to_numeric(df["N3"].astype(str).str.replace(",", "."), errors="coerce").to_numpy(),
        neb_layer_4=pd.to_numeric(df["N4"].astype(str).str.replace(",", "."), errors="coerce").to_numpy(),
    )
    neb_flat_hourly = fix_nebulosity(neb_data)

    humidity_flat_hourly_percent = pd.to_numeric(df["U"].astype(str).str.replace(",", "."), errors="coerce").to_numpy()
    humidity_flat_hourly = normalise_humidity(humidity_flat_hourly_percent)

    whole_clean_data_meteo_hour = MeteoData(
        wind_flat_hourly,
        solar_flat_hourly_W_M2,
        neb_flat_hourly,
        humidity_flat_hourly,
        datetimes_flat_hourly,
        60,
    )

    return whole_clean_data_meteo_hour


def clean_data_meteo(csv_path: Path, target_year: int, target_month: int) -> MeteoData:

    whole_almost_clean_meteo_hourly = get_data_meteo(csv_path)

    cropped_almost_clean_meteo_hourly = utils.slice_month(whole_almost_clean_meteo_hourly, target_year, target_month)
    cropped_clean_meteo_hourly = cropped_almost_clean_meteo_hourly.interpolate_nan()
    cropped_clean_meteo_10min = cropped_clean_meteo_hourly.expand_hour_to_10min()

    return cropped_clean_meteo_10min


def get_meteo_file_temporary(station_name: str, target_year: int, target_month: int) -> Path:
    """
    Résout le chemin du fichier météo. Configuration de transition.
    """
    # Rétrocompatibilité stricte pour tes données de test (Juillet/Août 2023)
    if target_year == 2023 and target_month in [7, 8]:
        if station_name.lower() == "rennes":
            return cfg.DIR_METEO / "meteo_rennes_20230701_2020901.csv"
        elif station_name.lower() == "toulouse":
            return cfg.DIR_METEO / "meteo_toulouse_20230701_2020901.csv"
            
    # La future logique cible à implémenter quand tu auras standardisé tes dossiers
    future_target_path = cfg.DIR_METEO / station_name / f"meteo_{target_year}_{target_month:02d}.csv"
    
    if future_target_path.exists():
        return future_target_path
        
    raise FileNotFoundError(
        f"Fichier météo non configuré ou introuvable pour {station_name} ({target_month:02d}/{target_year}). "
        f"Chemin attendu : {future_target_path}"
    )


def check_data_meteo_is_perfect():
    return
