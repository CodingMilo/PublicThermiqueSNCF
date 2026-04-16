import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def plot_sobol_indices(Si, problem, output_path=None):
    """Barplot des indices S1 et ST"""
    # On trie pour l'affichage selon l'indice total
    names = np.array(problem['names'])
    order = np.argsort(Si['ST'])[::-1]
    
    names_sorted = names[order]
    s1_sorted = Si['S1'][order]
    st_sorted = Si['ST'][order]
    s1_conf_sorted = Si['S1_conf'][order]
    st_conf_sorted = Si['ST_conf'][order]

    plt.figure(figsize=(12, 6))
    x = np.arange(len(names))
    width = 0.35

    plt.bar(x - width/2, s1_sorted, width, yerr=s1_conf_sorted, label='S1 (Effet direct)', capsize=5)
    plt.bar(x + width/2, st_sorted, width, yerr=st_conf_sorted, label='ST (Total + Interactions)', capsize=5)

    plt.ylabel('Indice de Sensibilité')
    plt.title('Analyse de Sobol - Importance Globale')
    plt.xticks(x, names_sorted, rotation=45, ha='right')
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path)
        print(f"Graphique sauvegarde dans '{output_path}'")
    plt.close()


def plot_second_order_heatmap(Si, problem, output_path=None):
    """Heatmap des interactions (S2)"""
    s2_matrix = Si['S2']
    names = problem['names']
    
    # Nettoyage : On met NaN sur la diagonale et la partie triangulaire inf
    # car la matrice est symétrique et la diagonale n'a pas de sens pour S2
    mask = np.tril(np.ones_like(s2_matrix, dtype=bool))
    s2_masked = np.copy(s2_matrix)
    s2_masked[mask] = np.nan

    plt.figure(figsize=(10, 8))
    
    sns.heatmap(s2_masked, xticklabels=names, yticklabels=names, 
                    cmap="viridis", annot=False, cbar_kws={'label': 'Indice S2 (Interaction)'})
    plt.title("Interactions du Second Ordre (S2)")
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path)
        print(f"Heatmap sauvegardee dans '{output_path}'")
    plt.close()
