from typing import Dict, List, Any

class ParameterConfigService:
    @staticmethod
    def get_params_for_terms(active_terms: Dict[str, bool]) -> List[str]:
        """Retourne la liste des paramètres concernés par les termes actifs."""
        mapping = {
            "solar": ["alpha_rail"],
            "convection": ["a_conv", "b_conv", "n_conv"],
            "radiation": ["epsilon_rail", "sky_view_factor", "sky_p1", "sky_p2", "neb_factor"],
            "conduction": ["k_ground", "hour_lag", "hour_tau"],
            "latent": ["beta_wet"] 
        }
        
        needed_params = set()
        for term, active in active_terms.items():
            if active:
                needed_params.update(mapping.get(term, []))
                if term == "latent":
                    needed_params.update(mapping.get("convection", []))
                    
        return sorted(list(needed_params))

    @staticmethod
    def get_default_params() -> List[Dict[str, Any]]:
        """Valeurs par défaut du ParameterManager."""
        defaults = [
            ("a_conv", 0.01, 9.0, 15.0, False),
            ("b_conv", 0.01, 1.2, 10.0, False),
            ("alpha_rail", 0.4, 1.0, 1.0, False),
            ("epsilon_rail", 0.4, 1.0, 1.0, False),
            ("n_conv", 0.5, 1.0, 1.1, False),
            ("sky_view_factor", 0.0, 0.75, 1.0, False),
            ("sky_p1", 1e-6, 9.365e-06, 2e-5, False),
            ("sky_p2", 1.6, 2.0, 2.0, False),
            ("neb_factor", 0.0, 1.0, 1.5, False),
            ("k_ground", 0.0, 1.0, 1.2, True),
            ("hour_lag", 0.0, 2.0, 4.0, True),
            ("hour_tau", 0.0, 4.0, 6.0, True),
            ("beta_wet", 0.0, 0.5, 1.0, True),
        ]
        return [{"name": n, "min": mi, "value": v, "max": ma, "is_fixed": f} for n, mi, v, ma, f in defaults]
