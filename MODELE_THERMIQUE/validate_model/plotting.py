from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence
import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


def _load_payload(result_json_path: str | Path) -> Dict[str, Any]:
    path = Path(result_json_path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _extract_runs(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    runs = payload.get("output", {}).get("runs", [])
    if not runs:
        raise ValueError("No run data found in the JSON payload.")
    return runs


def _plot_rmse_overview(runs: Sequence[Dict[str, Any]]) -> None:
    run_ids = np.arange(1, len(runs) + 1)
    rmse_train = np.array([row["train"]["rmse_total"] for row in runs], dtype=float)
    rmse_test = np.array([row["test"]["rmse_total"] for row in runs], dtype=float)
    rmse_ratio = rmse_test / rmse_train

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)

    axes[0].plot(run_ids, rmse_train, marker="o", label="Train")
    axes[0].plot(run_ids, rmse_test, marker="o", label="Test")
    axes[0].set_title("RMSE Train/Test par run")
    axes[0].set_xlabel("Run")
    axes[0].set_ylabel("RMSE (degC)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    min_val = min(float(np.min(rmse_train)), float(np.min(rmse_test)))
    max_val = max(float(np.max(rmse_train)), float(np.max(rmse_test)))
    pad = 0.05 * (max_val - min_val if max_val > min_val else 1.0)

    axes[1].scatter(rmse_train, rmse_test)
    axes[1].plot([min_val - pad, max_val + pad], [min_val - pad, max_val + pad], linestyle="--", color="gray")
    axes[1].set_title("RMSE Test vs RMSE Train")
    axes[1].set_xlabel("RMSE Train (degC)")
    axes[1].set_ylabel("RMSE Test (degC)")
    axes[1].grid(alpha=0.3)

    axes[2].bar(run_ids, rmse_ratio)
    axes[2].axhline(1.0, linestyle="--", color="gray")
    axes[2].set_title("Ratio RMSE Test / Train")
    axes[2].set_xlabel("Run")
    axes[2].set_ylabel("Ratio")
    axes[2].grid(alpha=0.3)

    fig.suptitle("Validation Modele - Vue RMSE", fontsize=13)
    plt.show()


def _plot_parameter_stability(runs: Sequence[Dict[str, Any]]) -> None:
    param_names = list(runs[0]["best_params"].keys())
    values_matrix = {
        p: np.array([row["best_params"][p] for row in runs], dtype=float)
        for p in param_names
    }

    n_params = len(param_names)
    n_cols = 3
    n_rows = int(np.ceil(n_params / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 3.2 * n_rows), constrained_layout=True)
    axes_flat = np.atleast_1d(axes).ravel()

    run_ids = np.arange(1, len(runs) + 1)

    for i, p_name in enumerate(param_names):
        ax = axes_flat[i]
        vals = values_matrix[p_name]
        ax.plot(run_ids, vals, marker="o")
        ax.set_title(p_name)
        ax.set_xlabel("Run")
        ax.set_ylabel("Valeur")
        ax.grid(alpha=0.3)

    for j in range(n_params, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle("Stabilite des Parametres Optimises", fontsize=13)
    plt.show()


def _extract_daily_max_gaps(eval_payload: Dict[str, Any]) -> np.ndarray:
    daily_rows = eval_payload.get("daily", [])
    if not daily_rows:
        return np.array([], dtype=float)

    if "max_gap" in daily_rows[0]:
        return np.array([row["max_gap"] for row in daily_rows], dtype=float)

    # Compatibility with old JSON payloads that used absolute daily gap.
    if "max_abs_gap" in daily_rows[0]:
        return np.array([row["max_abs_gap"] for row in daily_rows], dtype=float)

    return np.array([], dtype=float)


def _plot_max_metrics_if_present(runs: Sequence[Dict[str, Any]]) -> None:
    train_distributions = [_extract_daily_max_gaps(row["train"]) for row in runs]
    test_distributions = [_extract_daily_max_gaps(row["test"]) for row in runs]

    if any(values.size == 0 for values in (train_distributions + test_distributions)):
        return

    run_ids = np.arange(1, len(runs) + 1, dtype=float)
    train_positions = run_ids - 0.18
    test_positions = run_ids + 0.18

    fig, ax = plt.subplots(1, 1, figsize=(14, 5.0), constrained_layout=True)

    meanprops = {
        "marker": "o",
        "markerfacecolor": "black",
        "markeredgecolor": "black",
        "markersize": 4,
    }

    train_box = ax.boxplot(
        train_distributions,
        positions=train_positions,
        widths=0.3,
        patch_artist=True,
        showmeans=True,
        meanprops=meanprops,
        boxprops={"facecolor": "#4C78A8", "alpha": 0.45, "edgecolor": "#4C78A8"},
        whiskerprops={"color": "#4C78A8"},
        capprops={"color": "#4C78A8"},
        medianprops={"color": "#1F3552", "linewidth": 1.4},
    )
    test_box = ax.boxplot(
        test_distributions,
        positions=test_positions,
        widths=0.3,
        patch_artist=True,
        showmeans=True,
        meanprops=meanprops,
        boxprops={"facecolor": "#F58518", "alpha": 0.45, "edgecolor": "#F58518"},
        whiskerprops={"color": "#F58518"},
        capprops={"color": "#F58518"},
        medianprops={"color": "#9C4F00", "linewidth": 1.4},
    )

    for flier in train_box["fliers"]:
        flier.set(marker=".", markerfacecolor="#4C78A8", markeredgecolor="#4C78A8", alpha=0.35)
    for flier in test_box["fliers"]:
        flier.set(marker=".", markerfacecolor="#F58518", markeredgecolor="#F58518", alpha=0.35)

    ax.axhline(0.0, linestyle="--", color="gray", linewidth=1.0)
    ax.set_title("Distribution journaliere des ecarts algebriques de max")
    ax.set_xlabel("Run")
    ax.set_ylabel("max_sim - max_obs (degC)")
    ax.set_xticks(run_ids)
    ax.set_xticklabels([str(int(i)) for i in run_ids])
    ax.grid(axis="y", alpha=0.3)

    ax.legend(
        handles=[
            Patch(facecolor="#4C78A8", edgecolor="#4C78A8", alpha=0.45, label="Train"),
            Patch(facecolor="#F58518", edgecolor="#F58518", alpha=0.45, label="Test"),
            Line2D([0], [0], marker="o", color="black", linestyle="None", label="Moyenne run"),
        ],
        loc="best",
    )

    fig.suptitle("Validation Modele - Boites a Moustaches des Ecarts de Max", fontsize=13)
    plt.show()


def plot_validation_report(result_json_path: str | Path, show_max_metrics: bool = True) -> Dict[str, Any]:
    payload = _load_payload(result_json_path)
    runs = _extract_runs(payload)

    _plot_rmse_overview(runs)
    _plot_parameter_stability(runs)

    if show_max_metrics:
        _plot_max_metrics_if_present(runs)

    return payload
