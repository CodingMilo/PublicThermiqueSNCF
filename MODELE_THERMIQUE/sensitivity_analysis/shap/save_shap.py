import pandas as pd
import numpy as np

def save_shap_results(shap_values, X_df, names):
    """Sauvegarde les valeurs moyennes d'importance"""
    # L'importance globale est la moyenne des valeurs absolues des SHAP values
    global_importance = np.abs(shap_values).mean(0)
    
    df_res = pd.DataFrame({
        'Variable': names,
        'Mean(|SHAP|)': global_importance
    }).sort_values(by='Mean(|SHAP|)', ascending=False)

    # La persistence dashboard est centralisee dans ResultManager.
    return df_res
