from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any
import numpy as np

@dataclass
class ParamSpecification:
    name: str
    value: float              # Valeur actuelle / initiale
    min_val: float            # Borne inférieure (Physique)
    max_val: float            # Borne supérieure (Physique)
    is_fixed: bool = False    # Si True, ne sera pas touché par l'optimiseur
 
    @property
    def bounds(self) -> Tuple[float, float]:
        return (self.min_val, self.max_val)


class ParameterManager:
    """
    Gère la conversion entre les noms lisibles et les arrays pour numba et scipy.
    """
    
    def __init__(self):
        self._specs: Dict[str, ParamSpecification] = {}
        self._index_map: Optional[Dict[str, int]] = None

    def add(self, name: str, min_val: float, val: float,  max_val: float, 
            is_fixed: bool = False) -> 'ParameterManager':
        self._specs[name] = ParamSpecification(name, val, min_val, max_val, is_fixed)
        self._index_map = None
        return self

    def get(self, name: str) -> float:
        return self._specs[name].value

    def set(self, name: str, value: float):
        if name in self._specs:
            self._specs[name].value = value
        else:
            raise KeyError(f"Paramètre '{name}' inconnu.")

    def __repr__(self):
            max_len = max(len(p.name) for p in self._specs.values())
            lines = [f"ParameterManager ({len(self._specs)} params):"]
            lines.append(f"  {'NOM':<{max_len}}   {'VALEUR':>10}     {'BORNES':<15}   {'ETAT'}")
            lines.append("-" * (max_len + 45))
            for p in self._specs.values():
                state = "[FIXED]" if p.is_fixed else "[OPT]"
                lines.append(
                    f"  {p.name:<{max_len}} : {p.value:>10.4g}   [{p.min_val:.3g}, {p.max_val:.3g}]   {state}"
                )
            return "\n".join(lines)

    def get_optimizable_vector(self) -> np.ndarray:
        return np.array([
            param.value for param in self._specs.values() if not param.is_fixed
        ], dtype=np.float64)

    def get_optimizable_bounds(self) -> List[Tuple[float, float]]:
        return [
            param.bounds for param in self._specs.values() if not param.is_fixed
        ]

    def update_from_vector(self, vector: np.ndarray):
        """Met à jour les valeurs internes à partir du vecteur x de Scipy."""
        active_params = [param for param in self._specs.values() if not param.is_fixed]
    
        for param, new_val in zip(active_params, vector):
            param.value = new_val


    def to_array(self) -> np.ndarray:
        """
        Renvoie le tableau COMPLET (fixés + optimisés) pour la simulation physique.
        L'ordre est garanti par l'ordre d'insertion.
        """
        return np.array([param.value for param in self._specs.values()], dtype=np.float64)

    def get_index_map(self) -> Dict[str, int]:
        """
        Renvoie un dictionnaire {nom: index} pour savoir où lire dans le tableau Numba.
        """
        if self._index_map is None:
            self._index_map = {name: i for i, name in enumerate(self._specs.keys())}
        return self._index_map
    
    
    def get_priors_config(self) -> List[ParamSpecification]:
        """Renvoie la liste des specs pour construire les Priors PyMC."""
        return [param for param in self._specs.values() if not param.is_fixed]


    