from enum import Enum, auto
from pathlib import Path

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