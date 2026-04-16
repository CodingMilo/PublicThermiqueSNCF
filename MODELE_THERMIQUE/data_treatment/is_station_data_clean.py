import calendar
from pathlib import Path
from datetime import datetime
import pandas as pd


STATION_COLUMNS_TO_CHECK = [
    "TIMESTAMP",
    "Batt_Volt_Avg",
    "PTemp_C_Avg",
    "Tp_Rail_1_Avg",
    "Tp_Rail_2_Avg",
    "Ambiante_Avg",
    "RH_Avg",
]


def _read_station_dataframe(file_path: Path, header_lines_count: int = 4) -> pd.DataFrame:
    with open(file_path, "r", encoding="utf-8") as f:
        _ = f.readline()
        header_line = f.readline()
    header = [col.strip() for col in header_line.strip().split(",")]

    df = pd.read_csv(
        file_path,
        skiprows=header_lines_count,
        header=None,
        names=header,
        usecols=STATION_COLUMNS_TO_CHECK,
        dtype=str,
    )
    df["TIMESTAMP"] = pd.to_datetime(df["TIMESTAMP"], format="%Y-%m-%d %H:%M:%S", errors="coerce")

    for col in STATION_COLUMNS_TO_CHECK:
        if col == "TIMESTAMP":
            continue
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", "."), errors="coerce")

    return df


def is_data_for_month_complete_in_file(file_path: Path, target_year: int, target_month: int) -> bool:
    """
    Charge un fichier station et vérifie qu'il contient un mois complet sans trous.
    """
    try:
        df = _read_station_dataframe(file_path)

        return is_month_complete_in_df(df, target_year, target_month)
    except Exception:
        return False

def is_month_complete_in_df(df: pd.DataFrame, target_year: int, target_month: int) -> bool:
    """
    Vérifie si un dataframe pré-chargé contient un mois complet de données sans valeurs aberrantes.
    """
    expected_rows = calendar.monthrange(target_year, target_month)[1] * 144

    # Le DataFrame en entrée a une colonne TIMESTAMP déjà convertie en datetime.
    mask = (df["TIMESTAMP"].dt.year == target_year) & (df["TIMESTAMP"].dt.month == target_month)
    df_month = df[mask]

    if len(df_month) != expected_rows:
        return False

    # Les données de capteurs sont toutes les colonnes sauf TIMESTAMP.
    data_cols = df_month.drop(columns=["TIMESTAMP"])
    
    if data_cols.isna().any().any():
        return False
        
    if (data_cols == -7999.0).any().any():
        return False

    return True


def is_station_data_clean(dir_path: str):
    EXPECTED_HEADERS = ['TIMESTAMP', 'RECORD', 'Batt_Volt_Avg', 'PTemp_C_Avg', 'Tp_Rail_1_Avg', 'Tp_Rail_2_Avg', 'Ambiante_Avg', 'RH_Avg']
    HEADER_LINES_COUNT = 4 
    MOIS_NOMS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]

    folder = Path(dir_path)
    if not folder.is_dir():
        print(f"Erreur : Le dossier {dir_path} n'existe pas.")
        return

    for file_path in folder.glob("*.dat"):
        file_name = file_path.name
        
        # 1. Vérification rapide de l'en-tête et extraction de l'année
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = [next(f) for _ in range(5)]
        except (UnicodeDecodeError, StopIteration):
            print(f"{file_name} : NON OK (Erreur de lecture ou fichier trop court)")
            continue

        header_columns = [col.strip() for col in lines[1].split(',')]
        if len(header_columns) < 8 or header_columns[:8] != EXPECTED_HEADERS:
            print(f"{file_name} : NON OK (En-tête des 8 premières colonnes incorrecte)")
            continue

        date_str = lines[4].split(',')[0].strip()
        try:
            target_year = datetime.strptime(date_str, "%Y-%m-%d %H:%M:%S").year
        except ValueError:
            print(f"{file_name} : NON OK (Format de date illisible sur la première ligne : {date_str})")
            continue

        # 2. Chargement unique et nettoyage du fichier avec Pandas
        try:
            df = _read_station_dataframe(file_path, header_lines_count=HEADER_LINES_COUNT)
        except Exception as e:
            print(f"{file_name} : NON OK (Erreur lors de l'analyse Pandas : {e})")
            continue

        # 3. Vérification de chaque mois
        complete_months = []
        for m in range(1, 13):
            if is_month_complete_in_df(df, target_year, m):
                complete_months.append(MOIS_NOMS[m-1])

        # 4. Verdict
        if len(complete_months) == 12:
            print(f"{file_name} : OK")
        else:
            if complete_months:
                print(f"{file_name} : INCOMPLET (Mois propres et complets : {', '.join(complete_months)})")
            else:
                print(f"{file_name} : INCOMPLET (Aucun mois complet)")

if __name__ == "__main__":
    SCRIPT_DIR = Path(__file__).parent.resolve() 
    BASE_DIR = SCRIPT_DIR.parent.parent / "DATA"
    DIR_STATION = BASE_DIR / "time_series" / "Toulouse"

    is_station_data_clean(DIR_STATION)