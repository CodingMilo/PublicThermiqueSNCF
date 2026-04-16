import pandas as pd

def save_sklearn_results(names, mean, std):
    df = pd.DataFrame({
        'Parametre': names,
        'Importance': mean,
        'Std': std
    }).sort_values(by='Importance', ascending=False)

    # La persistence dashboard est centralisee dans ResultManager.
    # On renvoie uniquement le DataFrame pour eviter des ecritures hors final/in_progress.
    return df
