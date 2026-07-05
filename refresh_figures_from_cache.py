"""Regenerate paper figures from saved experiment caches."""

from __future__ import annotations

import argparse
import os
import pickle

from config import Config
from visualize import (plot_combined_risk_dashboard, plot_combined_trajectories,
                       plot_risk_dashboard, plot_scalability, plot_sensitivity_heatmap,
                       plot_trajectories)


TRAJECTORY_METHODS = ("HERO-MPC", "GNN-MBRL-MPC", "D-GCBF-PPO", "GCBF+-MPC", "SCDMPC", "Linear MPC")


def _load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _first_seed_histories(cache):
    histories = {}
    risks = {}
    for method in TRAJECTORY_METHODS:
        mh = cache.get("histories", {}).get(method, [])
        mr = cache.get("risk_logs", {}).get(method, [])
        if mh:
            histories[method] = mh[0]["history"]
        if mr:
            risks[method] = mr[0]["risk"]
    return histories, risks


def _remove_unwanted(fig_dir):
    names = [
        "main_ablation_contribution",
        "main_performance_dashboard",
        "main_performance_table",
        "main_metric_bars",
        "open_team_performance_dashboard",
        "open_team_performance_table",
        "open_team_metric_bars",
    ]
    for stem in names:
        for ext in (".pdf", ".png"):
            path = os.path.join(fig_dir, stem + ext)
            if os.path.exists(path):
                os.remove(path)
    for file_name in os.listdir(fig_dir):
        if file_name.lower().endswith(".png"):
            os.remove(os.path.join(fig_dir, file_name))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=Config.RESULTS_DIR)
    args = parser.parse_args()

    Config.RESULTS_DIR = os.path.abspath(args.results_dir)
    Config.FIGURES_DIR = os.path.join(Config.RESULTS_DIR, "figures")
    Config.MODELS_DIR = os.path.join(Config.RESULTS_DIR, "models")
    os.makedirs(Config.FIGURES_DIR, exist_ok=True)

    _remove_unwanted(Config.FIGURES_DIR)

    loaded = {}
    for prefix in ("main", "open_team"):
        path = os.path.join(Config.MODELS_DIR, f"{prefix}_cache.pkl")
        if os.path.exists(path):
            cache = _load(path)
            histories, risks = _first_seed_histories(cache)
            loaded[prefix] = {"histories": histories, "risks": risks}
            plot_trajectories(histories, f"{prefix}_trajectories")
            plot_risk_dashboard(risks, f"{prefix}_risk_dashboard")

    if "main" in loaded and "open_team" in loaded:
        plot_combined_trajectories(loaded["main"]["histories"], loaded["open_team"]["histories"])
        plot_combined_risk_dashboard(loaded["main"]["risks"], loaded["open_team"]["risks"])

    path = os.path.join(Config.MODELS_DIR, "scalability_cache.pkl")
    if os.path.exists(path):
        cache = _load(path)
        plot_scalability(cache["summary_rows"], "exp2_scalability")

    path = os.path.join(Config.MODELS_DIR, "sensitivity_cache.pkl")
    if os.path.exists(path):
        cache = _load(path)
        plot_sensitivity_heatmap(cache["summary_rows"], "sensitivity_heatmap")

    print(f"Refreshed figures in {Config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
