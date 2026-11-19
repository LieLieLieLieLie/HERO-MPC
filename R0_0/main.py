"""HERO-MPC experiment runner.

Usage:
    python main.py fast
    python main.py full
    python main.py exp1
    python main.py exp2
    python main.py open
"""

from __future__ import annotations

import os
import pickle
import sys
import time
from typing import Dict, List

import numpy as np

from config import Config
from controllers import METHODS, build_controller
from envs import HeterogeneousFleetEnv
from metrics import aggregate, episode_metrics, latex_table, save_json, save_pickle, save_summary_csv
from visualize import (plot_combined_risk_dashboard, plot_combined_trajectories,
                       plot_metric_bars, plot_risk_dashboard,
                       plot_scalability, plot_sensitivity_heatmap, plot_trajectories)


def _fmt(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    return f"{m}m {s}s" if m else f"{s}s"


def run_episode(method: str, seed: int, n_agents: int = Config.DEFAULT_AGENTS,
                open_team: bool = False, verbose: bool = False, task_scale: float = 1.0):
    Config.set_seed(seed)
    env = HeterogeneousFleetEnv(n_agents=n_agents, seed=seed, open_team=open_team, task_scale=task_scale)
    ctrl = build_controller(method)
    ctrl.reset(env)
    compute_times: List[float] = []
    risk_log: List[float] = []
    for step in range(Config.SIM_STEPS):
        if env.all_finished():
            break
        t0 = time.perf_counter()
        actions = ctrl.act(env)
        compute_times.append(time.perf_counter() - t0)
        env.step(actions)
        if hasattr(ctrl, "last_risks"):
            active = env.active_mask()
            vals = np.asarray(ctrl.last_risks)[active]
            risk_log.append(float(np.mean(vals)) if len(vals) else 0.0)
        if verbose and step % 40 == 0:
            print(f"    {method:18s} seed={seed:3d} step={step:3d}")
    metrics = episode_metrics(env, compute_times)
    return metrics, env.history, risk_log


def experiment_main(seeds: List[int], methods: List[str] = METHODS, open_team: bool = False,
                    n_agents: int = Config.DEFAULT_AGENTS):
    all_records: Dict[str, List[dict]] = {m: [] for m in methods}
    histories = {}
    risk_logs = {}
    method_histories = {m: [] for m in methods}
    method_risks = {m: [] for m in methods}
    for method in methods:
        print(f"  Running {method} ...")
        for k, seed in enumerate(seeds):
            rec, hist, risk = run_episode(method, seed, n_agents=n_agents, open_team=open_team)
            all_records[method].append(rec)
            method_histories[method].append({"seed": seed, "history": hist})
            method_risks[method].append({"seed": seed, "risk": risk})
            trajectory_methods = ("HERO-MPC", "GNN-MBRL-MPC", "D-GCBF-PPO",
                                  "GCBF+-MPC", "SCDMPC", "Linear MPC")
            if k == 0 and method in trajectory_methods:
                histories[method] = hist
                risk_logs[method] = risk
            print(
                f"    seed={seed:3d} SR={rec['success_rate']:.2f} "
                f"CR={rec['collision_rate']:.2f} MC={rec['min_clearance']:.2f}"
            )
    rows = []
    for method, records in all_records.items():
        row = {"method": method}
        row.update(aggregate(records))
        rows.append(row)
    suffix = "open_team" if open_team else "main"
    save_json(os.path.join(Config.LOGS_DIR, f"{suffix}_raw.json"), all_records)
    save_summary_csv(os.path.join(Config.TABLES_DIR, f"{suffix}_summary.csv"), rows)
    latex_table(os.path.join(Config.TABLES_DIR, f"{suffix}_summary.tex"), rows)
    cache = {
        "suffix": suffix,
        "seeds": seeds,
        "methods": methods,
        "n_agents": n_agents,
        "open_team": open_team,
        "records": all_records,
        "summary_rows": rows,
        "histories": method_histories,
        "risk_logs": method_risks,
    }
    save_pickle(os.path.join(Config.MODELS_DIR, f"{suffix}_cache.pkl"), cache)
    save_json(os.path.join(Config.MODELS_DIR, f"{suffix}_summary.json"), rows)
    plot_metric_bars(rows, f"{suffix}_metric_bars")
    plot_trajectories(histories, f"{suffix}_trajectories")
    plot_risk_dashboard(risk_logs, f"{suffix}_risk_dashboard")
    return rows


def experiment_scalability(seeds: List[int]):
    methods = ["HERO-MPC", "GNN-MBRL-MPC", "D-GCBF-PPO", "GCBF+-MPC", "SCDMPC", "Linear MPC"]
    rows = []
    raw = []
    for n_agents in Config.SCALABILITY_COUNTS:
        print(f"  Scalability: {n_agents} agents")
        task_scale = max(1.0, np.sqrt(n_agents / Config.DEFAULT_AGENTS))
        base_steps = Config.SIM_STEPS
        try:
            Config.SIM_STEPS = int(round(base_steps * task_scale))
            for method in methods:
                records = []
                for seed in seeds:
                    rec, _, _ = run_episode(method, seed + n_agents, n_agents=n_agents,
                                            task_scale=task_scale)
                    records.append(rec)
                    raw.append({"agents": n_agents, "method": method, "seed": seed,
                                "task_scale": task_scale, "metrics": rec})
                row = {"method": method, "agents": n_agents}
                row.update(aggregate(records))
                rows.append(row)
                print(f"    {method:15s} SR={row['success_rate_mean']:.2f} CR={row['collision_rate_mean']:.2f}")
        finally:
            Config.SIM_STEPS = base_steps
    save_summary_csv(os.path.join(Config.TABLES_DIR, "scalability_summary.csv"), rows)
    save_pickle(os.path.join(Config.MODELS_DIR, "scalability_cache.pkl"), {
        "seeds": seeds,
        "agent_counts": Config.SCALABILITY_COUNTS,
        "methods": methods,
        "raw": raw,
        "summary_rows": rows,
    })
    save_json(os.path.join(Config.MODELS_DIR, "scalability_summary.json"), rows)
    plot_scalability(rows)
    return rows


def experiment_sensitivity(seeds: List[int]):
    base_risk = Config.W_RISK
    base_margin = Config.BASE_MARGIN
    risk_values = [3.2, 4.5, 5.8]
    margin_values = [0.35, 0.45, 0.60]
    rows = []
    raw = []
    try:
        for margin in margin_values:
            for risk in risk_values:
                Config.BASE_MARGIN = margin
                Config.W_RISK = risk
                records = []
                print(f"  Sensitivity: margin={margin:.2f}, risk={risk:.1f}")
                for seed in seeds:
                    rec, _, _ = run_episode("HERO-MPC", seed + int(100 * margin) + int(10 * risk))
                    records.append(rec)
                    raw.append({"base_margin": margin, "risk_weight": risk, "seed": seed, "metrics": rec})
                row = {"base_margin": margin, "risk_weight": risk}
                row.update(aggregate(records))
                rows.append(row)
                print(f"    SR={row['success_rate_mean']:.2f} CR={row['collision_rate_mean']:.2f} MC={row['min_clearance_mean']:.2f}")
    finally:
        Config.W_RISK = base_risk
        Config.BASE_MARGIN = base_margin
    save_summary_csv(os.path.join(Config.TABLES_DIR, "sensitivity_summary.csv"), rows)
    save_pickle(os.path.join(Config.MODELS_DIR, "sensitivity_cache.pkl"), {
        "seeds": seeds,
        "raw": raw,
        "summary_rows": rows,
        "risk_values": risk_values,
        "margin_values": margin_values,
    })
    save_json(os.path.join(Config.MODELS_DIR, "sensitivity_summary.json"), rows)
    plot_sensitivity_heatmap(rows)
    return rows


TRAJECTORY_METHODS = ("HERO-MPC", "GNN-MBRL-MPC", "D-GCBF-PPO",
                      "GCBF+-MPC", "SCDMPC", "Linear MPC")


def _first_seed_histories(cache: dict):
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


def generate_combined_figures() -> None:
    main_path = os.path.join(Config.MODELS_DIR, "main_cache.pkl")
    open_path = os.path.join(Config.MODELS_DIR, "open_team_cache.pkl")
    if not (os.path.exists(main_path) and os.path.exists(open_path)):
        return
    with open(main_path, "rb") as f:
        main_cache = pickle.load(f)
    with open(open_path, "rb") as f:
        open_cache = pickle.load(f)
    main_hist, main_risk = _first_seed_histories(main_cache)
    open_hist, open_risk = _first_seed_histories(open_cache)
    plot_combined_trajectories(main_hist, open_hist)
    plot_combined_risk_dashboard(main_risk, open_risk)


def print_table(rows: List[dict]) -> None:
    print("\nMethod              SR(%)   CR(%)   MC(m)   CT(s)  ms/step")
    print("-" * 62)
    for r in rows:
        print(
            f"{r['method']:<18s}"
            f"{100*r['success_rate_mean']:6.1f} "
            f"{100*r['collision_rate_mean']:7.1f} "
            f"{r['min_clearance_mean']:7.2f} "
            f"{r['completion_time_mean']:7.2f} "
            f"{r['avg_compute_ms_mean']:8.1f}"
        )


def main():
    mode = sys.argv[1].lower() if len(sys.argv) > 1 else "fast"
    seeds = Config.FAST_SEEDS if mode == "fast" else Config.SEEDS
    if mode == "fast":
        Config.SIM_STEPS = 170
        Config.HORIZON = 5
        Config.SCALABILITY_COUNTS = [8, 12]
        Config.FAST_SEEDS = [2]
        seeds = Config.FAST_SEEDS
    t0 = time.time()
    print("=" * 72)
    print(f"HERO-MPC experiments | mode={mode} | seeds={seeds}")
    print("=" * 72)
    if mode in ("fast", "full", "exp1"):
        rows = experiment_main(seeds)
        print_table(rows)
    if mode in ("fast", "full", "exp2"):
        sc_rows = experiment_scalability(seeds[:2] if mode == "fast" else seeds[:3])
        save_json(os.path.join(Config.LOGS_DIR, "scalability_raw.json"), sc_rows)
    if mode in ("full", "exp5"):
        experiment_sensitivity(seeds[:2])
    if mode in ("full", "open"):
        rows = experiment_main(seeds[:3], open_team=True, n_agents=16)
        print_table(rows)
        generate_combined_figures()
    print(f"\nDone in {_fmt(time.time() - t0)}")
    print(f"Results: {Config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
