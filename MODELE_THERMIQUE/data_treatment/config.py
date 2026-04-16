from enum import Enum, auto
from pathlib import Path


# Constantes

DELTA_T_MEAS_MIN = 10.0    # Intervalle de mesure en minutes
INTERVALLE_BY_DAY = int(24 * 60 // DELTA_T_MEAS_MIN) # 144 intervalles par jour
DELTA_T_S = DELTA_T_MEAS_MIN*60


# Chemins

SCRIPT_DIR = Path(__file__).parent.resolve() 
BASE_DIR = SCRIPT_DIR.parent.parent / "DATA"
DIR_STATION = BASE_DIR / "time_series"
DIR_METEO = BASE_DIR / "meteo"

MAPPING_CITY = {
    "Rennes 2023": {
        "station": DIR_STATION / "Rennes 2023 [53807].dat",
        "meteo": DIR_METEO / "meteo_rennes_20230701_2020901.csv",
    },
    "Toulouse 2023": {
        "station": DIR_STATION / "Toulouse 2023 [53807].dat",
        "meteo": DIR_METEO / "meteo_toulouse_20230701_2020901.csv",
    },
}



class DateTimeFormat(Enum):
    SPLIT_DATE_TIME = auto()
    COMPACT_YYYYMMDDHH = auto()

