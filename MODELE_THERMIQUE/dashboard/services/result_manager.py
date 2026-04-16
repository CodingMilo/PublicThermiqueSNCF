import json
import hashlib
from pathlib import Path
from typing import Any, Dict, Optional


class ResultManager:
    def __init__(self, results_dir: Optional[str] = None):
        if results_dir is None:
            # On se base sur le dossier parent de 'dashboard'
            base_dir = Path(__file__).resolve().parents[2]
            self.results_dir = base_dir / "compute_results"
        else:
            self.results_dir = Path(results_dir)

        self.final_dir = self.results_dir / "final"
        self.in_progress_dir = self.results_dir / "in_progress"

        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.final_dir.mkdir(parents=True, exist_ok=True)
        self.in_progress_dir.mkdir(parents=True, exist_ok=True)

    def _result_ext(self, result_type: str) -> str:
        return ".nc" if result_type == "inference" else ".json"

    def _final_result_path(self, config_hash: str, result_type: str) -> Path:
        type_dir = self.final_dir / result_type
        type_dir.mkdir(parents=True, exist_ok=True)
        return type_dir / f"{config_hash}{self._result_ext(result_type)}"

    def _partial_result_path(self, config_hash: str, result_type: str) -> Path:
        type_dir = self.in_progress_dir / result_type
        type_dir.mkdir(parents=True, exist_ok=True)
        return type_dir / f"{config_hash}.json"

    def _generate_hash(self, config: Dict[str, Any], result_type: str = "sim") -> str:
        """Génère un hash unique à partir de la configuration et du type."""
        # On inclut le type dans le hash pour éviter les collisions entre types différents ayant la même config
        config_copy = config.copy()
        config_copy["_result_type"] = result_type
        config_str = json.dumps(config_copy, sort_keys=True)
        return hashlib.sha256(config_str.encode()).hexdigest()

    def get_result(self, config: Dict[str, Any], result_type: str = "sim") -> Optional[Dict[str, Any]]:
        """Récupère un résultat existant si le hash correspond."""
        config_hash = self._generate_hash(config, result_type)

        file_path = self._final_result_path(config_hash, result_type)

        if file_path.exists():
            if result_type == "inference":
                import arviz as az
                return {"config": config, "output": az.from_netcdf(str(file_path))}
            else:
                with open(file_path, "r") as f:
                    return json.load(f)
        return None

    def save_result(self, config: Dict[str, Any], output: Any, result_type: str = "sim"):
        """Sauvegarde le résultat."""
        config_hash = self._generate_hash(config, result_type)
        file_path = self._final_result_path(config_hash, result_type)
        
        if result_type == "inference":
            output.to_netcdf(str(file_path))
        else:
            data = {
                "config": config,
                "output": output
            }
            with open(file_path, "w") as f:
                json.dump(data, f, indent=4, default=lambda x: x.tolist() if hasattr(x, 'tolist') else x)

        # Nettoyage d'un éventuel fichier de progression une fois le résultat final disponible.
        partial_path = self._partial_result_path(config_hash, result_type)
        if partial_path.exists():
            partial_path.unlink()
        
        return config_hash

    def get_partial_result(self, config: Dict[str, Any], result_type: str) -> Optional[Any]:
        """Récupère un résultat partiel pour les calculs longs."""
        config_hash = self._generate_hash(config, result_type)
        file_path = self._partial_result_path(config_hash, result_type)

        if file_path.exists():
            try:
                with open(file_path, "r") as f:
                    return json.load(f)
            except json.JSONDecodeError:
                return None
        return None

    def save_partial_result(self, config: Dict[str, Any], result_type: str, data: Any):
        """Sauvegarde un résultat partiel."""
        config_hash = self._generate_hash(config, result_type)
        file_path = self._partial_result_path(config_hash, result_type)
        temp_path = file_path.with_suffix('.tmp')
        
        with open(temp_path, "w") as f:
            json.dump(data, f, default=lambda x: x.tolist() if hasattr(x, 'tolist') else x)
            
        temp_path.replace(file_path)
