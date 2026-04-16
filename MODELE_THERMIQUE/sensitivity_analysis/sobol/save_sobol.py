import pandas as pd


def save_results_csv(Si, problem):
    # Sauvegarde S1 et ST
    df_results = pd.DataFrame({
        'Parametre': problem['names'],
        'S1 (Direct)': Si['S1'],
        'S1_Conf': Si['S1_conf'],
        'ST (Total)': Si['ST'],
        'ST_Conf': Si['ST_conf']
    }).sort_values(by='ST (Total)', ascending=False)

    # La persistence dashboard est centralisee dans ResultManager.
    return df_results

