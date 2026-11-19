"""Metrics and table utilities for CROS-MPC."""

import csv
import json
import os
import pickle
from typing import Dict, List

import numpy as np

from config import Config


def episode_metrics(env, compute_times: List[float]) -> Dict[str, float]:
    active_ever = np.array([env.t >= s.active_from for s in env.specs], dtype=bool)
    valid = active_ever
    n_valid = max(1, int(np.sum(valid)))
    success = env.done & (~env.collided) & valid
    collision_agents = env.collided & valid
    finite_clearance = env.min_pair_clearance[valid]
    finite_clearance = finite_clearance[np.isfinite(finite_clearance)]
    if len(finite_clearance) == 0:
        min_clearance = float("nan")
    else:
        min_clearance = float(np.min(finite_clearance))
    finish = env.finish_step[success]
    if len(finish) == 0:
        completion_time = Config.SIM_STEPS * Config.DT
    else:
        completion_time = float(np.nanmean(finish) * Config.DT)
    return {
        "success_rate": float(np.sum(success) / n_valid),
        "collision_rate": float(np.sum(collision_agents) / n_valid),
        "safety_compliance": float(np.mean(finite_clearance >= 0.0)) if len(finite_clearance) else 1.0,
        "min_clearance": min_clearance,
        "completion_time": completion_time,
        "travel_distance": float(np.mean(env.travel[valid])),
        "avg_compute_ms": float(np.mean(compute_times) * 1000.0) if compute_times else 0.0,
        "active_agents": float(n_valid),
    }


def aggregate(records: List[Dict[str, float]]) -> Dict[str, float]:
    keys = records[0].keys()
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in records], dtype=float)
        out[f"{k}_mean"] = float(np.nanmean(vals))
        out[f"{k}_std"] = float(np.nanstd(vals))
    return out


def save_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def save_pickle(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)


def save_summary_csv(path: str, rows: List[Dict[str, float]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        return
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def latex_table(path: str, rows: List[Dict[str, float]]) -> None:
    metrics = [
        ("success_rate", "SR $\\uparrow$", 100.0, ".1f"),
        ("collision_rate", "CR $\\downarrow$", 100.0, ".1f"),
        ("min_clearance", "MC $\\uparrow$", 1.0, ".2f"),
        ("completion_time", "CT $\\downarrow$", 1.0, ".2f"),
        ("avg_compute_ms", "Time $\\downarrow$", 1.0, ".1f"),
    ]
    lines = ["\\begin{tabular}{lccccc}", "\\toprule"]
    lines.append("Method & " + " & ".join(m[1] for m in metrics) + " \\\\")
    lines.append("\\midrule")
    for row in rows:
        vals = []
        for key, _, scale, fmt in metrics:
            mean = row[f"{key}_mean"] * scale
            std = row[f"{key}_std"] * scale
            vals.append(f"${mean:{fmt}}\\pm{std:{fmt}}$")
        lines.append(row["method"] + " & " + " & ".join(vals) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
