from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
import hashlib
import json
import time

import numpy as np

from data_treatment.main_loader import TimeSeries, get_complete_data_for_simulation
from model.parameters import ParameterManager
from model.thermal_model import ActiveTerms
from optimization.optimization import SolverParams, run_hypercube_optimization
import model.engine_model as EM
import model.physical_constants as PC
import model.utils_model as UM
from dashboard.services.simulation.config import ParameterConfigService
from utils_analyze.utils import compute_rmse


RESULT_TYPE = "validate_model"


@dataclass
class DayChunk:
    station_name: str
    day_key: str
    T0_rail_K: float
    targets_C: np.ndarray
    meteo_tuple: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


class DailyBatchObjective:
    def __init__(
        self,
        day_chunks: Sequence[DayChunk],
        param_manager: ParameterManager,
        solver_params: SolverParams,
        model_terms: ActiveTerms,
    ):
        self.day_chunks = list(day_chunks)
        self.param_manager = param_manager
        self.solver_params = solver_params
        self.model_terms = model_terms

        self.idx_map = UM.create_index_map(list(self.param_manager._specs.keys()))
        index_map = self.param_manager.get_index_map()
        self.hour_lag_idx = index_map.get("hour_lag", -1)
        self.hour_tau_idx = index_map.get("hour_tau", -1)
        self.solver_type_int = 1 if solver_params.solver_type_differential_equation == "rk4" else 0

    def _simulate_with_full_params(
        self,
        full_params: np.ndarray,
    ) -> Tuple[List[str], List[np.ndarray], List[np.ndarray]]:
        day_keys: List[str] = []
        pred_days: List[np.ndarray] = []
        obs_days: List[np.ndarray] = []

        for chunk in self.day_chunks:
            T_sim_K = EM.run_simulation_engine(
                chunk.T0_rail_K,
                chunk.meteo_tuple,
                full_params,
                self.idx_map,
                dt_data=600.0,
                dt_solver=self.solver_params.dt_solver,
                solver_type=self.solver_type_int,
                model=self.model_terms,
                hour_lag_idx=self.hour_lag_idx,
                hour_tau_idx=self.hour_tau_idx,
            )
            T_sim_C = T_sim_K - PC.T_REF_K
            day_keys.append(chunk.day_key)
            pred_days.append(T_sim_C)
            obs_days.append(chunk.targets_C)

        return day_keys, pred_days, obs_days

    def objective(self, x: np.ndarray) -> float:
        self.param_manager.update_from_vector(x)
        full_params = self.param_manager.to_array()
        _, pred_days, obs_days = self._simulate_with_full_params(full_params)

        pred_concat = np.concatenate(pred_days)
        obs_concat = np.concatenate(obs_days)
        return float(compute_rmse(pred_concat, obs_concat))

    def optimize(self) -> Dict[str, Any]:
        x0 = self.param_manager.get_optimizable_vector()
        bounds = self.param_manager.get_optimizable_bounds()

        start = time.time()

        if len(x0) == 0:
            rmse = self.objective(np.array([], dtype=np.float64))
            return {
                "x": [],
                "fun": float(rmse),
                "success": True,
                "message": "No optimizable parameters.",
                "nit": 0,
                "nfev": 1,
                "elapsed_seconds": float(time.time() - start),
            }

        if self.solver_params.solver_type_optimization != "hypercube":
            raise ValueError("This pipeline expects solver_type_optimization='hypercube'.")

        res = run_hypercube_optimization(
            objective_fn=self.objective,
            bounds=bounds,
            x0=x0,
            n_starts=self.solver_params.max_iter_optimization,
            max_iter_local=self.solver_params.N_size,
        )
        self.param_manager.update_from_vector(res.x)

        return {
            "x": res.x.tolist(),
            "fun": float(res.fun),
            "success": bool(getattr(res, "success", True)),
            "message": str(getattr(res, "message", "")),
            "nit": int(getattr(res, "nit", -1)) if getattr(res, "nit", None) is not None else -1,
            "nfev": int(getattr(res, "nfev", -1)) if getattr(res, "nfev", None) is not None else -1,
            "elapsed_seconds": float(time.time() - start),
        }

    def simulate_current(self) -> Tuple[List[str], List[np.ndarray], List[np.ndarray]]:
        full_params = self.param_manager.to_array()
        return self._simulate_with_full_params(full_params)


def _result_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "compute_results" / "validate_model"


def _hash_config(config: Dict[str, Any], result_type: str = RESULT_TYPE) -> str:
    payload = dict(config)
    payload["_result_type"] = result_type
    payload_str = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(payload_str.encode("utf-8")).hexdigest()


def _result_path_from_config(config: Dict[str, Any]) -> Path:
    cfg_hash = _hash_config(config, result_type=RESULT_TYPE)
    return _result_dir() / f"{cfg_hash}.json"


def _to_python(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _to_python(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_python(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return value


def _save_result(config: Dict[str, Any], output: Dict[str, Any]) -> Path:
    result_dir = _result_dir()
    result_dir.mkdir(parents=True, exist_ok=True)

    result_path = _result_path_from_config(config)
    temp_path = result_path.with_suffix(".tmp")

    payload = {
        "config": _to_python(config),
        "output": _to_python(output),
    }

    with temp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    temp_path.replace(result_path)
    return result_path


def load_validation_result(path_or_hash: str | Path) -> Dict[str, Any]:
    candidate = Path(path_or_hash)

    if candidate.exists() and candidate.is_file():
        with candidate.open("r", encoding="utf-8") as f:
            return json.load(f)

    hashed_path = _result_dir() / f"{candidate}.json"
    if not hashed_path.exists():
        raise FileNotFoundError(f"Validation result not found for: {path_or_hash}")

    with hashed_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _build_fixed_active_terms() -> Dict[str, bool]:
    return {
        "solar": True,
        "convection": True,
        "radiation": True,
        "conduction": False,
        "latent": False,
    }


def _build_fixed_solver_params() -> Dict[str, Any]:
    return {
        "dt_solver": 60.0,
        "solver_type_differential_equation": "euler",
        "solver_type_optimization": "hypercube",
        "max_iter_optimization": 40,
        "N_size": 20,
    }


def _build_parameter_manager(active_terms_dict: Dict[str, bool], freeze_neb_factor: bool) -> ParameterManager:
    needed_params = set(ParameterConfigService.get_params_for_terms(active_terms_dict))
    default_params = ParameterConfigService.get_default_params()

    manager = ParameterManager()
    for p in default_params:
        if p["name"] not in needed_params:
            continue

        is_fixed = bool(p["is_fixed"])
        if freeze_neb_factor and p["name"] == "neb_factor":
            is_fixed = True

        manager.add(
            p["name"],
            min_val=float(p["min"]),
            val=float(p["value"]),
            max_val=float(p["max"]),
            is_fixed=is_fixed,
        )

    return manager


def _build_solver_params(solver_cfg: Dict[str, Any]) -> SolverParams:
    return SolverParams(
        dt_solver=float(solver_cfg["dt_solver"]),
        solver_type_differential_equation=str(solver_cfg["solver_type_differential_equation"]),
        solver_type_optimization=str(solver_cfg["solver_type_optimization"]),
        max_iter_optimization=int(solver_cfg["max_iter_optimization"]),
        N_size=int(solver_cfg["N_size"]),
    )


def _build_active_terms(active_terms_dict: Dict[str, bool]) -> ActiveTerms:
    return ActiveTerms(
        solar=active_terms_dict["solar"],
        convection=active_terms_dict["convection"],
        radiation=active_terms_dict["radiation"],
        conduction=active_terms_dict["conduction"],
        latent=active_terms_dict["latent"],
    )


def _load_two_months_timeseries(station_name: str, target_year: int, target_months: Sequence[int]) -> TimeSeries:
    month_series = [
        get_complete_data_for_simulation(
            station_name=station_name,
            target_year=target_year,
            target_month=int(month),
        )
        for month in target_months
    ]

    datetimes = np.concatenate([ts.datetimes for ts in month_series])
    T_rail = np.concatenate([ts.T_rail_C for ts in month_series])
    T_air = np.concatenate([ts.T_air_C for ts in month_series])
    wind = np.concatenate([ts.wind for ts in month_series])
    solar = np.concatenate([ts.solar for ts in month_series])
    neb = np.concatenate([ts.neb for ts in month_series])
    humidity = np.concatenate([ts.humidity for ts in month_series])

    order = np.argsort(datetimes)

    return TimeSeries(
        datetimes=datetimes[order],
        T_rail_C=T_rail[order],
        T_air_C=T_air[order],
        wind=wind[order],
        solar=solar[order],
        neb=neb[order],
        humidity=humidity[order],
    )


def split_timeseries_by_day(timeserie: TimeSeries) -> List[TimeSeries]:
    day_tags = timeserie.datetimes.astype("datetime64[D]")
    unique_days = np.unique(day_tags)

    day_series: List[TimeSeries] = []
    for day in unique_days:
        mask = day_tags == day
        day_series.append(timeserie.filter_by_mask(mask))

    return day_series


def _to_day_chunks(day_series: Sequence[TimeSeries], station_name: str) -> List[DayChunk]:
    chunks: List[DayChunk] = []

    for day_ts in day_series:
        date_key = np.datetime_as_string(day_ts.datetimes[0].astype("datetime64[D]"), unit="D")
        day_key = f"{station_name}:{date_key}"
        T0_rail_K = float(day_ts.T_rail_C[0] + PC.T_REF_K)

        meteo_tuple = (
            np.ascontiguousarray(day_ts.T_air_C + PC.T_REF_K),
            np.ascontiguousarray(day_ts.solar),
            np.ascontiguousarray(day_ts.wind),
            np.ascontiguousarray(day_ts.neb),
            np.ascontiguousarray(day_ts.humidity),
        )

        chunks.append(
            DayChunk(
                station_name=station_name,
                day_key=day_key,
                T0_rail_K=T0_rail_K,
                targets_C=np.ascontiguousarray(day_ts.T_rail_C),
                meteo_tuple=meteo_tuple,
            )
        )

    return chunks


def _load_day_chunks_for_stations(
    station_names: Sequence[str],
    target_year: int,
    target_months: Sequence[int],
) -> List[DayChunk]:
    day_chunks: List[DayChunk] = []

    for station_name in station_names:
        full_ts = _load_two_months_timeseries(
            station_name=station_name,
            target_year=target_year,
            target_months=target_months,
        )
        station_day_series = split_timeseries_by_day(full_ts)
        day_chunks.extend(_to_day_chunks(station_day_series, station_name=station_name))

    return sorted(day_chunks, key=lambda chunk: (chunk.station_name, chunk.day_key))


def _sample_train_test_indices(n_days: int, n_train_days: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    all_idx = np.arange(n_days, dtype=int)
    train_idx = np.sort(rng.choice(all_idx, size=n_train_days, replace=False))

    test_mask = np.ones(n_days, dtype=bool)
    test_mask[train_idx] = False
    test_idx = all_idx[test_mask]

    return train_idx, test_idx


def _build_eval_payload(
    day_keys: Sequence[str],
    pred_days: Sequence[np.ndarray],
    obs_days: Sequence[np.ndarray],
    compute_max_metrics: bool,
) -> Dict[str, Any]:
    pred_concat = np.concatenate(pred_days)
    obs_concat = np.concatenate(obs_days)
    rmse_total = float(compute_rmse(pred_concat, obs_concat))

    daily_records: List[Dict[str, Any]] = []
    for day_key, pred_day, obs_day in zip(day_keys, pred_days, obs_days):
        record = {
            "day": day_key,
            "rmse": float(compute_rmse(pred_day, obs_day)),
        }
        if compute_max_metrics:
            sim_max = float(np.max(pred_day))
            obs_max = float(np.max(obs_day))
            record["sim_max"] = sim_max
            record["obs_max"] = obs_max
            record["max_gap"] = float(sim_max - obs_max)

        daily_records.append(record)

    payload: Dict[str, Any] = {
        "rmse_total": rmse_total,
        "daily": daily_records,
    }

    if compute_max_metrics:
        sim_global_max = float(np.max(pred_concat))
        obs_global_max = float(np.max(obs_concat))
        daily_gaps = np.array([row["max_gap"] for row in daily_records], dtype=float)

        payload["max_metrics"] = {
            "global": {
                "sim_global_max": sim_global_max,
                "obs_global_max": obs_global_max,
                "global_gap": float(sim_global_max - obs_global_max),
            },
            "daily": {
                "gaps": daily_gaps.tolist(),
                "mean_gap": float(np.mean(daily_gaps)),
                "median_gap": float(np.median(daily_gaps)),
                "min_gap": float(np.min(daily_gaps)),
                "max_gap": float(np.max(daily_gaps)),
            },
        }

    return payload


def _parameter_values(param_manager: ParameterManager) -> Dict[str, float]:
    return {name: float(spec.value) for name, spec in param_manager._specs.items()}


def _parameter_state_for_config(
    active_terms_dict: Dict[str, bool],
    freeze_neb_factor: bool,
) -> List[Dict[str, Any]]:
    needed_params = set(ParameterConfigService.get_params_for_terms(active_terms_dict))
    default_params = ParameterConfigService.get_default_params()

    selected: List[Dict[str, Any]] = []
    for p in default_params:
        if p["name"] not in needed_params:
            continue

        is_fixed = bool(p["is_fixed"])
        if freeze_neb_factor and p["name"] == "neb_factor":
            is_fixed = True

        selected.append(
            {
                "name": p["name"],
                "min": float(p["min"]),
                "value": float(p["value"]),
                "max": float(p["max"]),
                "is_fixed": is_fixed,
            }
        )

    return selected


def _summarize_runs(run_records: Sequence[Dict[str, Any]], compute_max_metrics: bool) -> Dict[str, Any]:
    rmse_train = np.array([row["train"]["rmse_total"] for row in run_records], dtype=float)
    rmse_test = np.array([row["test"]["rmse_total"] for row in run_records], dtype=float)
    rmse_gap = rmse_test - rmse_train
    rmse_ratio = rmse_test / rmse_train

    summary: Dict[str, Any] = {
        "rmse_train": {
            "mean": float(np.mean(rmse_train)),
            "std": float(np.std(rmse_train)),
            "min": float(np.min(rmse_train)),
            "max": float(np.max(rmse_train)),
        },
        "rmse_test": {
            "mean": float(np.mean(rmse_test)),
            "std": float(np.std(rmse_test)),
            "min": float(np.min(rmse_test)),
            "max": float(np.max(rmse_test)),
        },
        "rmse_gap_test_minus_train": {
            "mean": float(np.mean(rmse_gap)),
            "std": float(np.std(rmse_gap)),
            "min": float(np.min(rmse_gap)),
            "max": float(np.max(rmse_gap)),
        },
        "rmse_ratio_test_over_train": {
            "mean": float(np.mean(rmse_ratio)),
            "std": float(np.std(rmse_ratio)),
            "min": float(np.min(rmse_ratio)),
            "max": float(np.max(rmse_ratio)),
        },
    }

    param_names = list(run_records[0]["best_params"].keys())
    params_summary: Dict[str, Dict[str, float | None]] = {}

    for name in param_names:
        values = np.array([row["best_params"][name] for row in run_records], dtype=float)
        mean_val = float(np.mean(values))
        std_val = float(np.std(values))
        cv_val = None if mean_val == 0.0 else float(std_val / abs(mean_val))
        params_summary[name] = {
            "mean": mean_val,
            "std": std_val,
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "cv": cv_val,
        }

    summary["best_params"] = params_summary

    if compute_max_metrics:
        train_global_gap = np.array([row["train"]["max_metrics"]["global"]["global_gap"] for row in run_records], dtype=float)
        test_global_gap = np.array([row["test"]["max_metrics"]["global"]["global_gap"] for row in run_records], dtype=float)
        train_daily_mean_gap = np.array([row["train"]["max_metrics"]["daily"]["mean_gap"] for row in run_records], dtype=float)
        test_daily_mean_gap = np.array([row["test"]["max_metrics"]["daily"]["mean_gap"] for row in run_records], dtype=float)

        summary["max_metrics"] = {
            "train_global_gap": {
                "mean": float(np.mean(train_global_gap)),
                "std": float(np.std(train_global_gap)),
                "min": float(np.min(train_global_gap)),
                "max": float(np.max(train_global_gap)),
            },
            "test_global_gap": {
                "mean": float(np.mean(test_global_gap)),
                "std": float(np.std(test_global_gap)),
                "min": float(np.min(test_global_gap)),
                "max": float(np.max(test_global_gap)),
            },
            "train_mean_daily_gap": {
                "mean": float(np.mean(train_daily_mean_gap)),
                "std": float(np.std(train_daily_mean_gap)),
                "min": float(np.min(train_daily_mean_gap)),
                "max": float(np.max(train_daily_mean_gap)),
            },
            "test_mean_daily_gap": {
                "mean": float(np.mean(test_daily_mean_gap)),
                "std": float(np.std(test_daily_mean_gap)),
                "min": float(np.min(test_daily_mean_gap)),
                "max": float(np.max(test_daily_mean_gap)),
            },
        }

    return summary


def _build_run_record(
    run_id: int,
    run_seed: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    day_chunks: Sequence[DayChunk],
    optimization: Dict[str, Any],
    best_params: Dict[str, float],
    train_eval: Dict[str, Any],
    test_eval: Dict[str, Any],
) -> Dict[str, Any]:
    train_labels = [day_chunks[i].day_key for i in train_idx]
    test_labels = [day_chunks[i].day_key for i in test_idx]

    rmse_train = float(train_eval["rmse_total"])
    rmse_test = float(test_eval["rmse_total"])

    return {
        "run_id": run_id,
        "run_seed": run_seed,
        "train_day_indices": train_idx.tolist(),
        "test_day_indices": test_idx.tolist(),
        "train_day_labels": train_labels,
        "test_day_labels": test_labels,
        "optimization": optimization,
        "best_params": best_params,
        "train": train_eval,
        "test": test_eval,
        "rmse_gap_test_minus_train": float(rmse_test - rmse_train),
        "rmse_ratio_test_over_train": float(rmse_test / rmse_train),
    }


def run_fixed_validation_pipeline(
    n_train_days: int = 20,
    n_repeats: int = 10,
    random_seed: int = 42,
    compute_max_metrics: bool = True,
    freeze_neb_factor: bool = True,
    use_cache: bool = True,
    station_names: Sequence[str] | None = None,
) -> Dict[str, Any]:
    active_terms = _build_fixed_active_terms()
    solver_cfg = _build_fixed_solver_params()

    if station_names is None:
        station_names = ("Rennes", "Toulouse")

    station_names = [str(name) for name in station_names]
    if not station_names:
        raise ValueError("station_names must contain at least one station.")

    if n_repeats <= 0:
        raise ValueError("n_repeats must be strictly positive.")

    config: Dict[str, Any] = {
        "station_names": station_names,
        "target_year": 2023,
        "target_months": [7, 8],
        "n_train_days": int(n_train_days),
        "n_repeats": int(n_repeats),
        "random_seed": int(random_seed),
        "compute_max_metrics": bool(compute_max_metrics),
        "freeze_neb_factor": bool(freeze_neb_factor),
        "active_terms": active_terms,
        "solver_params": solver_cfg,
        "parameters": _parameter_state_for_config(active_terms, freeze_neb_factor=freeze_neb_factor),
    }

    result_path = _result_path_from_config(config)
    if use_cache and result_path.exists():
        return load_validation_result(result_path)

    pipeline_start = time.time()

    day_chunks = _load_day_chunks_for_stations(
        station_names=config["station_names"],
        target_year=config["target_year"],
        target_months=config["target_months"],
    )

    n_days_total = len(day_chunks)
    if n_train_days <= 0 or n_train_days >= n_days_total:
        raise ValueError("n_train_days must be > 0 and strictly lower than the number of available days.")

    solver_params = _build_solver_params(solver_cfg)
    model_terms = _build_active_terms(active_terms)

    master_rng = np.random.default_rng(random_seed)
    run_records: List[Dict[str, Any]] = []

    for run_idx in range(n_repeats):
        run_seed = int(master_rng.integers(0, 2**32 - 1))
        run_rng = np.random.default_rng(run_seed)

        train_idx, test_idx = _sample_train_test_indices(
            n_days=n_days_total,
            n_train_days=n_train_days,
            rng=run_rng,
        )

        train_chunks = [day_chunks[i] for i in train_idx]
        test_chunks = [day_chunks[i] for i in test_idx]

        param_manager = _build_parameter_manager(active_terms, freeze_neb_factor=freeze_neb_factor)

        trainer = DailyBatchObjective(
            day_chunks=train_chunks,
            param_manager=param_manager,
            solver_params=solver_params,
            model_terms=model_terms,
        )
        optimization = trainer.optimize()

        train_day_keys, train_pred_days, train_obs_days = trainer.simulate_current()
        train_eval = _build_eval_payload(
            day_keys=train_day_keys,
            pred_days=train_pred_days,
            obs_days=train_obs_days,
            compute_max_metrics=compute_max_metrics,
        )

        tester = DailyBatchObjective(
            day_chunks=test_chunks,
            param_manager=param_manager,
            solver_params=solver_params,
            model_terms=model_terms,
        )
        test_day_keys, test_pred_days, test_obs_days = tester.simulate_current()
        test_eval = _build_eval_payload(
            day_keys=test_day_keys,
            pred_days=test_pred_days,
            obs_days=test_obs_days,
            compute_max_metrics=compute_max_metrics,
        )

        run_records.append(
            _build_run_record(
                run_id=run_idx + 1,
                run_seed=run_seed,
                train_idx=train_idx,
                test_idx=test_idx,
                day_chunks=day_chunks,
                optimization=optimization,
                best_params=_parameter_values(param_manager),
                train_eval=train_eval,
                test_eval=test_eval,
            )
        )

    summary = _summarize_runs(run_records, compute_max_metrics=compute_max_metrics)

    output = {
        "n_days_total": n_days_total,
        "n_train_days": int(n_train_days),
        "n_test_days": int(n_days_total - n_train_days),
        "runs": run_records,
        "summary": summary,
        "pipeline_elapsed_seconds": float(time.time() - pipeline_start),
    }

    save_path = _save_result(config=config, output=output)
    result = {
        "config": config,
        "output": output,
        "result_path": str(save_path),
        "config_hash": _hash_config(config, result_type=RESULT_TYPE),
    }
    return _to_python(result)


def run_and_save_fixed_validation(
    n_train_days: int = 20,
    n_repeats: int = 10,
    random_seed: int = 42,
    compute_max_metrics: bool = True,
    freeze_neb_factor: bool = True,
    use_cache: bool = True,
    station_names: Sequence[str] | None = None,
) -> Dict[str, Any]:
    return run_fixed_validation_pipeline(
        n_train_days=n_train_days,
        n_repeats=n_repeats,
        random_seed=random_seed,
        compute_max_metrics=compute_max_metrics,
        freeze_neb_factor=freeze_neb_factor,
        use_cache=use_cache,
        station_names=station_names,
    )
