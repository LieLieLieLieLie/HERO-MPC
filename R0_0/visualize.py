"""Plotting helpers for HERO-MPC."""

import os
from typing import Dict, List

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from config import Config


plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "figure.dpi": 220,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _save(fig, name: str) -> None:
    os.makedirs(Config.FIGURES_DIR, exist_ok=True)
    path = os.path.join(Config.FIGURES_DIR, f"{name}.pdf")
    try:
        fig.savefig(path)
    except PermissionError:
        fallback = os.path.join(Config.FIGURES_DIR, f"{name}_updated.pdf")
        fig.savefig(fallback)
        print(f"Could not overwrite open PDF, saved fallback: {fallback}")
    plt.close(fig)


def _draw_trajectory_panel(ax, method: str, hist: list, show_ylabel: bool = False) -> None:
    arr = np.array([h["pos"] for h in hist])
    collided = hist[-1]["collided"]
    done = hist[-1]["done"]
    for i in range(arr.shape[1]):
        color = "#D94841" if method == "HERO-MPC" else "#4C78A8"
        alpha = 0.95 if not collided[i] else 0.55
        ax.plot(arr[:, i, 0], arr[:, i, 1], color=color, alpha=alpha, lw=2.35)
        ax.scatter(arr[0, i, 0], arr[0, i, 1], marker="o", s=46, color="#333333")
        ax.scatter(arr[-1, i, 0], arr[-1, i, 1], marker="x" if collided[i] else "s",
                   s=74, color="#D94841" if not done[i] else "#2A9D55")
    ax.axhline(0, color="#cccccc", lw=0.8)
    ax.axvline(0, color="#cccccc", lw=0.8)
    ax.set_title(method, fontsize=23, fontweight="bold")
    ax.set_aspect("equal")
    ax.set_xlim(-26, 26)
    ax.set_ylim(-26, 26)
    ax.grid(True, ls=":", lw=0.5)
    ax.set_xlabel("x (m)", fontsize=23)
    if show_ylabel:
        ax.set_ylabel("y (m)", fontsize=23)
    ax.tick_params(labelsize=21)


def plot_trajectories(histories: Dict[str, list], name: str = "exp1_trajectories") -> None:
    n = len(histories)
    fig, axes = plt.subplots(1, n, figsize=(4.65 * n, 4.9), sharex=True, sharey=True)
    axes = np.array(axes).reshape(-1)
    for ax, (method, hist) in zip(axes, histories.items()):
        _draw_trajectory_panel(ax, method, hist, show_ylabel=ax is axes[0])
    fig.tight_layout(w_pad=0.7)
    _save(fig, name)


def plot_combined_trajectories(fixed_histories: Dict[str, list], open_histories: Dict[str, list],
                               name: str = "combined_trajectories") -> None:
    methods = [m for m in fixed_histories if m in open_histories]
    fig, axes = plt.subplots(2, len(methods), figsize=(4.65 * len(methods), 11.8),
                             sharex=True, sharey=True)
    for row, (label, histories) in enumerate((("Fixed team", fixed_histories),
                                              ("Dynamic open-team", open_histories))):
        for col, method in enumerate(methods):
            _draw_trajectory_panel(axes[row, col], method, histories[method], show_ylabel=col == 0)
    fig.subplots_adjust(left=0.04, right=0.995, bottom=0.065, top=0.92,
                        wspace=0.24, hspace=0.00)
    for row, label in enumerate(("Fixed team", "Dynamic open-team")):
        y = axes[row, 0].get_position().y1 + 0.034
        fig.text(0.5, y, label, ha="center", va="bottom", fontsize=27, fontweight="bold")
    _save(fig, name)


def plot_metric_bars(rows: List[dict], name: str = "exp1_metric_bars") -> None:
    return


def plot_performance_table(rows: List[dict], name: str = "main_performance_table") -> None:
    headers = ["Method", "SR (%)", "CR (%)", "SC (%)", "MC (m)", "CT (s)", "ms"]
    body = []
    for r in rows:
        body.append([
            r["method"],
            f"{100*r['success_rate_mean']:.1f}",
            f"{100*r['collision_rate_mean']:.1f}",
            f"{100*r['safety_compliance_mean']:.1f}",
            f"{r['min_clearance_mean']:.2f}",
            f"{r['completion_time_mean']:.2f}",
            f"{r['avg_compute_ms_mean']:.1f}",
        ])
    fig, ax = plt.subplots(figsize=(10.8, 0.46 * len(body) + 1.0))
    ax.axis("off")
    table = ax.table(cellText=body, colLabels=headers, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1.0, 1.35)
    for (row, col), cell in table.get_celld().items():
        cell.set_linewidth(0.5)
        if row == 0:
            cell.set_facecolor("#222222")
            cell.set_text_props(color="white", weight="bold")
        elif body[row-1][0] == "HERO-MPC":
            cell.set_facecolor("#FBE9E7")
            cell.set_text_props(weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#F7F7F7")
    _save(fig, name)


def plot_performance_dashboard(rows: List[dict], name: str = "main_performance_dashboard") -> None:
    methods = [r["method"] for r in rows]
    colors = [Config.METHOD_COLORS.get(m, "#999999") for m in methods]
    fig = plt.figure(figsize=(12.8, 7.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.2, 1.0, 1.0], height_ratios=[1.0, 1.0])
    ax0 = fig.add_subplot(gs[:, 0])
    x = [100*r["success_rate_mean"] for r in rows]
    y = [100*r["collision_rate_mean"] for r in rows]
    sizes = [90 + 90*max(0.0, r["min_clearance_mean"]) for r in rows]
    ax0.scatter(x, y, s=sizes, c=colors, alpha=0.88, edgecolor="white", linewidth=1.2)
    for r, xi, yi in zip(rows, x, y):
        ax0.annotate(r["method"], (xi, yi), fontsize=8, xytext=(4, 3), textcoords="offset points")
    ax0.set_xlabel("Success rate (%)")
    ax0.set_ylabel("Collision rate (%)")
    ax0.set_title("Safety-efficiency phase map")
    ax0.grid(True, ls=":", lw=0.5)
    ax0.set_xlim(-3, 105)
    ax0.set_ylim(-3, max(18, max(y)+8))

    panels = [
        ("safety_compliance_mean", "Safety compliance (%)", 100.0),
        ("min_clearance_mean", "Minimum clearance (m)", 1.0),
        ("completion_time_mean", "Completion time (s)", 1.0),
        ("avg_compute_ms_mean", "Compute time (ms)", 1.0),
    ]
    for ax, (key, label, scale) in zip([fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]),
                                        fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])], panels):
        vals = [r[key] * scale for r in rows]
        ax.barh(range(len(methods)), vals, color=colors, edgecolor="white", linewidth=0.8)
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels(methods, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(label)
        ax.grid(True, axis="x", ls=":", lw=0.5)
    fig.tight_layout()
    _save(fig, name)


def plot_scalability(rows: List[dict], name: str = "exp2_scalability") -> None:
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.6), sharex=True)
    axes = axes.reshape(-1)
    methods = sorted(set(r["method"] for r in rows))
    specs = [
        ("safe_success", "Safe success rate (%)", 100.0, (0, 105)),
        ("success_rate_mean", "Task success rate (%)", 100.0, (0, 105)),
        ("min_clearance_mean", "Minimum clearance (m)", 1.0, None),
        ("avg_compute_ms_mean", "Compute time (ms)", 1.0, None),
    ]
    for ax, (key, ylabel, scale, ylim) in zip(axes, specs):
        for method in methods:
            sub = sorted([r for r in rows if r["method"] == method], key=lambda x: x["agents"])
            x = [r["agents"] for r in sub]
            if key == "safe_success":
                y = [scale * r["success_rate_mean"] * (1.0 - r["collision_rate_mean"]) for r in sub]
            else:
                y = [scale * r[key] for r in sub]
            ax.plot(x, y, marker="o", markersize=7.0, lw=2.35,
                    color=Config.METHOD_COLORS.get(method), label=method)
        ax.set_xlabel("Number of agents", fontsize=24)
        ax.set_ylabel(ylabel, fontsize=24)
        if ylim:
            ax.set_ylim(*ylim)
        ax.grid(True, ls=":", lw=0.5)
        ax.set_xticks(Config.SCALABILITY_COUNTS)
        ax.tick_params(labelsize=22)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(labels), fontsize=21, frameon=True,
               loc="lower center", bbox_to_anchor=(0.5, 0.045),
               handlelength=2.2, columnspacing=1.2)
    fig.tight_layout(rect=(0.0, 0.17, 1.0, 1.0), w_pad=1.1)
    _save(fig, name)


def plot_risk_dashboard(risk_logs: Dict[str, List[float]], name: str = "exp3_risk_dashboard") -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.7))
    for method, vals in risk_logs.items():
        if len(vals) == 0:
            continue
        smooth = np.convolve(vals, np.ones(7) / 7.0, mode="same")
        ax.plot(smooth, lw=2.0, color=Config.METHOD_COLORS.get(method), label=method)
    ax.set_xlabel("Simulation step")
    ax.set_ylabel("Mean graph safety risk")
    ax.grid(True, ls=":", lw=0.5)
    ax.legend()
    _save(fig, name)


def _draw_risk_panel(ax, risk_logs: Dict[str, List[float]], title: str) -> None:
    for method, vals in risk_logs.items():
        if len(vals) == 0:
            continue
        smooth = np.convolve(vals, np.ones(7) / 7.0, mode="same")
        ax.plot(smooth, lw=2.0, color=Config.METHOD_COLORS.get(method), label=method)
    ax.set_title(title, fontsize=27, fontweight="bold")
    ax.set_xlabel("Simulation step", fontsize=25)
    ax.set_ylabel("Mean graph safety risk", fontsize=25)
    ax.grid(True, ls=":", lw=0.5)
    ax.tick_params(labelsize=23)


def plot_combined_risk_dashboard(fixed_risks: Dict[str, List[float]], open_risks: Dict[str, List[float]],
                                 name: str = "combined_risk_dashboard") -> None:
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 10.5), sharey=True)
    _draw_risk_panel(axes[0], fixed_risks, "Fixed team")
    _draw_risk_panel(axes[1], open_risks, "Dynamic open-team")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, fontsize=21, frameon=True,
               loc="lower center", bbox_to_anchor=(0.5, 0.015))
    fig.tight_layout(rect=(0.0, 0.13, 1.0, 1.0), h_pad=1.7)
    _save(fig, name)


def plot_ablation_contribution(rows: List[dict], name: str = "ablation_contribution") -> None:
    lookup = {r["method"]: r for r in rows}
    if "HERO-MPC" not in lookup:
        return
    base = lookup["HERO-MPC"]
    ablations = [m for m in ("w/o Roles", "w/o Adaptive Tube") if m in lookup]
    labels = ["SR loss (%)", "MC loss (m)", "CT increase (s)"]
    data = []
    for m in ablations:
        r = lookup[m]
        data.append([
            100 * (base["success_rate_mean"] - r["success_rate_mean"]),
            base["min_clearance_mean"] - r["min_clearance_mean"],
            r["completion_time_mean"] - base["completion_time_mean"],
        ])
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    data = np.array(data)
    x = np.arange(len(labels))
    width = 0.34
    for idx, m in enumerate(ablations):
        ax.bar(x + (idx - 0.5) * width, data[idx], width, label=m,
               color=Config.METHOD_COLORS.get(m, "#999999"), edgecolor="white")
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Component contribution relative to HERO-MPC")
    ax.grid(True, axis="y", ls=":", lw=0.5)
    ax.legend()
    _save(fig, name)


def plot_sensitivity_heatmap(rows: List[dict], name: str = "sensitivity_heatmap") -> None:
    if not rows:
        return
    risks = sorted(set(r["risk_weight"] for r in rows))
    margins = sorted(set(r["base_margin"] for r in rows))
    sr = np.full((len(margins), len(risks)), np.nan)
    cr = np.full_like(sr, np.nan)
    for r in rows:
        i = margins.index(r["base_margin"])
        j = risks.index(r["risk_weight"])
        sr[i, j] = 100 * r["success_rate_mean"]
        cr[i, j] = 100 * r["collision_rate_mean"]
    cmap = LinearSegmentedColormap.from_list("white_to_hero_red", ["#FFFFFF", "#FF4F4F"])
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    for ax, data, title, cmap in [
        (axes[0], sr, "Success rate (%)", cmap),
        (axes[1], cr, "Collision rate (%)", cmap),
    ]:
        im = ax.imshow(data, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=np.nanmax(data))
        ax.set_xticks(range(len(risks)))
        ax.set_xticklabels([f"{v:.1f}" for v in risks], fontsize=17)
        ax.set_yticks(range(len(margins)))
        ax.set_yticklabels([f"{v:.2f}" for v in margins], fontsize=17)
        ax.set_xlabel("Risk weight", fontsize=18)
        ax.set_title(title, fontsize=19, fontweight="bold")
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                ax.text(j, i, f"{data[i,j]:.1f}", ha="center", va="center", fontsize=15)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    axes[0].set_ylabel("Base margin", fontsize=18)
    fig.tight_layout()
    _save(fig, name)
