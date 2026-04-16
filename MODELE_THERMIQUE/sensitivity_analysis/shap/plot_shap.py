import matplotlib.pyplot as plt
import shap

def plot_shap_summary(explainer, shap_values, X_df, output_path=None):
    """Le fameux 'beeswarm' plot de SHAP"""
    plt.figure()
    shap.summary_plot(shap_values, X_df, show=False)
    plt.title("SHAP Summary Plot (Impact sur la RMSE)")
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path)
        print(f"Graphique sauvegarde : '{output_path}'")
    plt.close()

def plot_shap_bar(explainer, shap_values, X_df, output_path=None):
    """Barplot classique d'importance"""
    plt.figure()
    shap.summary_plot(shap_values, X_df, plot_type="bar", show=False)
    plt.title("Importance Globale des Paramètres (Mean |SHAP|)")
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path)
        print(f"Graphique sauvegarde : '{output_path}'")
    plt.close()
