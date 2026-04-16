import matplotlib.pyplot as plt

def plot_sklearn_importance(df_results):
    """Barplot des Importances de Permutation"""
    plt.figure(figsize=(10, 6))
    
    # Inversion pour avoir le plus important en haut
    df_plot = df_results.sort_values(by="Importance", ascending=True)
    
    plt.barh(df_plot['Parametre'], df_plot['Importance'], xerr=df_plot['Std'], capsize=5, color='teal')
    
    plt.xlabel('Diminution moyenne de la précision (Permutation Importance)')
    plt.title('Analyse de Sensibilité - Random Forest Surrogate')
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    # plt.savefig("sensitivity/sklearn_importance_plot.png")
    plt.show()
