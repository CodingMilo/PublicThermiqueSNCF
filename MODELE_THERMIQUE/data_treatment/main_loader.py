import numpy as np
from typing import List
import matplotlib.pyplot as plt
from data_treatment import config as cfg
import data_treatment.loader_meteo as DM
import data_treatment.loader_station as DS
from data_treatment import is_station_data_clean as clean
from dataclasses import dataclass


import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


@dataclass
class TimeSeries:
    datetimes: np.ndarray
    T_rail_C: np.ndarray
    T_air_C: np.ndarray
    wind: np.ndarray
    solar: np.ndarray
    neb: np.ndarray
    humidity: np.ndarray

    def get_time_mask(self, start_date: str, end_date: str) -> np.ndarray:
        """
        Génère un masque booléen pour filtrer les données entre start_date et end_date.
        start_date et end_date peuvent être des strings 'YYYY-MM-DD HH:MM' ou des objets datetime64.
        """
        t_start = np.datetime64(start_date)
        t_end = np.datetime64(end_date)
        mask = (self.datetimes >= t_start) & (self.datetimes < t_end)
        return mask

    def filter_by_mask(self, mask: np.ndarray) -> 'TimeSeries':
        """
        Retourne une nouvelle instance de TimeSeries filtrée selon le masque fourni. 
        Le masque doit être un tableau booléen de la même longueur que les données temporelles.
        """
        return TimeSeries(
            datetimes=self.datetimes[mask],
            T_rail_C=self.T_rail_C[mask],
            T_air_C=self.T_air_C[mask],
            wind=self.wind[mask],
            solar=self.solar[mask],
            neb=self.neb[mask],
            humidity=self.humidity[mask]
        )

def fusion_station_meteo(meteo : DM.MeteoData, station : DS.StationData) -> TimeSeries :
    """
    Fusionne les données de la station et de la météo en une seule instance de TimeSeries.
    """
    return TimeSeries(
        datetimes = station.datetimes,
        T_rail_C = station.T_rail_C,
        T_air_C = station.T_air_C,
        wind = meteo.wind,
        solar = meteo.solar,
        neb = meteo.neb,
        humidity = meteo.humidity
    )

def get_complete_data_for_simulation(
    station_name: str, target_year: int, target_month: int
) -> TimeSeries:
    """
    Récupère et fusionne les données de la station et de la météo pour une station, une année et un mois spécifiques.
    Args:
        station_name (str): Nom de la station (ex: "Rennes").
        target_year (int): Année cible (ex: 2023).
        target_month (int): Mois cible (1-12).
    """

    # 1. Résolution dynamique du fichier Station
    station_dir = cfg.DIR_STATION / station_name
    if not station_dir.exists():
         raise FileNotFoundError(f"Le dossier de la station '{station_name}' n'existe pas.")

    # Recherche de tous les fichiers contenant l'année dans leur nom
    candidate_files = sorted(station_dir.glob(f"{station_name} {target_year}*.dat"))
    
    if not candidate_files:
        raise FileNotFoundError(f"Aucun fichier trouvé pour {station_name} en {target_year}.")

    # 2. Vérification de la complétude des données pour le mois cible. On  sélectionne le premier fichier qui contient des données complètes pour le mois ciblé.
    selected_station_file = None
    for file_path in candidate_files:
        if clean.is_data_for_month_complete_in_file(file_path, target_year, target_month):
            selected_station_file = file_path
            break
            
    if not selected_station_file:
        raise ValueError(f"Données incomplètes ou introuvables pour {station_name} ({target_month:02d}/{target_year}).")

    selected_meteo_file = DM.get_meteo_file_temporary(station_name, target_year, target_month)

    # 3. Maintenant que nous avons les path des fichiers, on peut les charger et les fusionner. 
    clean_station_data = DS.clean_data_station(selected_station_file, target_year, target_month) 
    clean_meteo_data = DM.clean_data_meteo(selected_meteo_file, target_year, target_month)

    whole_clean_data = fusion_station_meteo(clean_meteo_data, clean_station_data)

    return whole_clean_data


def plot_daily_comparison(
    T_rail_C: np.ndarray, 
    T_air_C: np.ndarray, 
    day_index: int, 
    station_name: str, 
    month_name: str
) -> None:
    """
    Génère un graphique comparant la température de l'air et celle du rail pour une journée spécifique.

    Args:
        T_rail_C (np.ndarray): Matrice ou liste de vecteurs contenant les températures rail.
        T_air_C (np.ndarray): Matrice ou liste de vecteurs contenant les températures air.
        day_index (int): Index du jour à afficher dans les données fournies.
        station_name (str): Nom de la station pour le titre du graphique.
        month_name (str): Nom du mois pour le titre du graphique.
    
    Returns:
        None: La fonction affiche le graphique via matplotlib.pyplot.show().
    """
    nb_points = len(T_rail_C[day_index])
    # Création de l'axe temporel en heures (0h à 24h)
    time_h = np.arange(0, nb_points * 10, 10) / 60.0 

    plt.figure(figsize=(10, 6))
    plt.plot(time_h, T_air_C[day_index], color='red', label='T_air_C réelle', linewidth=1.5)
    plt.plot(time_h, T_rail_C[day_index], color='black', label='T_rail_C réelle', linewidth=1.5)
    
    plt.xlabel('Heure [h]')
    plt.ylabel('Température [°C]')
    plt.title(f"{station_name} - {month_name.capitalize()} 2023 - Jour {day_index + 1}")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.show()
