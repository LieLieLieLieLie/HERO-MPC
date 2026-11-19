"""Build paper exhibits and numerical claims from CUDA records and experiment summaries."""

import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

from baselines import BENCHMARKS as CORE, METHOD_COLORS as COLORS, canonical_method
from config import Config
from study import FEATURES, GROUPS, SEEDS, interval, needs_direction_confirmation, tasks
from audit import summarize_recovery

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper" / "R0_1"
FIGURES = PAPER / "figures"
RESULTS = Path(__file__).with_name("results")
ABLATION_SUMMARY = json.loads((RESULTS / "ablation_summary.json").read_text(encoding="utf-8"))
WAREHOUSE = ROOT / "MuJoCo" / "results"
ABLATIONS = ("No roles", "Fixed objective padding", "No preview", "No continuation", "Class priority")
OCCLUSION_METHODS = ("CROS-MPC", "UA-MPPI", "Fixed objective padding")
WAREHOUSE_VARIANTS = ("No roles", "Fixed objective padding", "No waiting", "No rack cost", "No lane cost")
STRESSES = ("weak brakes", "delay", "disturbed", "combined")
GAINS = (("brake_gain", r"$\kappa_b$"), ("age_gain", r"$\kappa_\tau$"),
         ("density_gain", r"$\kappa_n$"), ("base_margin", r"$m_0$"),
         ("risk_weight", r"$q_r$"))
WORD, RESULTS_BY_KEY = {}, {}


def read_records(source):
    items = json.loads(source.read_text(encoding="utf-8"))
    rows = [item.get("record", item) for item in items]
    for row in rows:
        row["method"] = canonical_method(row["method"])
    return rows


def load():
    for group in GROUPS:
        source = RESULTS / "cuda_evaluation" / f"{group}.json"
        records = read_records(source)
        patched = RESULTS / "cuda_direction_confirmation" / f"{group}.json"
        replacements = {}
        if patched.exists():
            for r in read_records(patched):
                replacements[r["count"], r["scenario"], r["method"], r["seed"]] = r
        for count, condition, method in tasks(group):
            rows = [row for row in records if (row["count"], row["scenario"], row["method"])
                    == (count, condition, method)]
            if patched.exists() and needs_direction_confirmation(condition, method):
                rows = [replacements[count, condition, method, seed] for seed in SEEDS]
            rows.sort(key=lambda row: row["seed"])
            if tuple(row["seed"] for row in rows) != SEEDS or any(r["backend"] != "cuda" for r in rows):
                raise ValueError(f"Incomplete CUDA group {group}: {count}, {condition}, {method}")
            RESULTS_BY_KEY[group, count, condition, method] = rows
    for group in ("scale", "open"):
        coverage = group + "_coverage"
        source = RESULTS / "cuda_evaluation" / f"{coverage}.json"
        rows = read_records(source)
        for count, condition, method in tasks(coverage):
            selected = sorted((r for r in rows if (r["count"], r["scenario"], r["method"])
                               == (count, condition, method)), key=lambda r: r["seed"])
            if tuple(r["seed"] for r in selected) != SEEDS or any(r["backend"] != "cuda" for r in selected):
                raise ValueError(f"Incomplete CUDA coverage: {coverage}, {count}, {method}")
            RESULTS_BY_KEY[group, count, condition, method] = selected
    for method in CORE:
        RESULTS_BY_KEY["scale", 12, "nominal", method] = data("main", method)
    source = WAREHOUSE / "cuda_lane_evaluation.json"
    records = read_records(source)
    reference_seeds = (2503, 2510, 2517, 2526, 2529, 2538, 2553, 2562)
    for method in (*CORE, *WAREHOUSE_VARIANTS):
        rows = sorted((r for r in records if r["method"] == method), key=lambda r: r["seed"])
        if tuple(r["seed"] for r in rows) != reference_seeds or not all(
                r["backend"] == "mujoco_warp_cuda" for r in rows):
            raise ValueError(f"Incomplete CUDA warehouse group: {method}")
        RESULTS_BY_KEY["mujoco", 8, "warehouse", method] = rows
    records = read_records(WAREHOUSE / "cuda_occlusion.json")
    for method in OCCLUSION_METHODS:
        rows = sorted((r for r in records if r["method"] == method), key=lambda r: r["seed"])
        if tuple(r["seed"] for r in rows) != reference_seeds or not all(
                r.get("occlusion") and r["backend"] == "mujoco_warp_cuda" for r in rows):
            raise ValueError(f"Incomplete CUDA occlusion group: {method}")
        RESULTS_BY_KEY["mujoco", 8, "occlusion", method] = rows
    source = RESULTS / "cuda_evaluation" / "latency.json"
    if source.exists():
        records = read_records(source)
        for count, condition, method in tasks("latency"):
            rows = sorted((r for r in records if (r["count"], r["scenario"], r["method"])
                           == (count, condition, method)), key=lambda r: r["seed"])
            if tuple(r["seed"] for r in rows) != SEEDS or any(r["backend"] != "cuda" for r in rows):
                raise ValueError(f"Incomplete CUDA latency repeat: {count}, {method}")
            RESULTS_BY_KEY["latency", count, condition, method] = rows
    source = RESULTS / "cuda_evaluation" / "latency_density.json"
    rows = read_records(source)
    if tuple(r["seed"] for r in rows) != SEEDS or any(r["backend"] != "cuda" or
            len(r["wall_ms"]) != len(r["max_degree"]) for r in rows):
        raise ValueError("Incomplete CUDA neighborhood-density timing")
    RESULTS_BY_KEY["latency_density", 20, "nominal", CORE[0]] = rows


def data(group, method="CROS-MPC", condition="nominal", count=12):
    return RESULTS_BY_KEY[group, count, condition, method]


def latency_data(method="CROS-MPC", count=12):
    return RESULTS_BY_KEY.get(("latency", count, "nominal", method), data("scale", method, count=count))


def gain_data(gain, factor):
    group = "objective_gains" if gain in ("base_margin", "risk_weight") else "gains"
    return data(group, f"{factor}x {gain}", "combined")


def values(rows, field):
    return np.asarray([r[field] for r in rows])


def mean(rows, field, factor=1):
    return float(factor * values(rows, field).mean())


def ablation_mean(method, condition, field, factor=1):
    summary = ABLATION_SUMMARY.get(method, {}).get(condition, {})
    if field in summary:
        return factor * summary[field]
    return mean(data("ablation", method, condition), field, factor)


def ci(numbers, factor=100, bounds=None, digits=1):
    point, low, high = interval(factor * np.asarray(numbers))
    if bounds is not None:
        low, high = max(low, bounds[0]), min(high, bounds[1])
    return f"{point:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def rate(rows, field="success_rate"):
    return ci(values(rows, field), bounds=(0, 100))


def difference(full, other, field="success_rate"):
    if not np.array_equal(values(full, "seed"), values(other, "seed")):
        raise ValueError("Seed mismatch in a paired contrast")
    return values(full, field) - values(other, field)


def timing(rows):
    samples = np.concatenate([r["wall_ms"] for r in rows])
    return np.mean(samples), *np.percentile(samples, (95, 99)), samples.max()


def audit(rows, h):
    records = [r["audit"][str(h)] for r in rows]
    errors = np.concatenate([r["errors"] for r in records])
    return errors, sum(r["heuristic_under"] for r in records), sum(r["under"] for r in records)


def table(key, caption, headers, rows, layout, wide=False, ranking=None,
          fill_width=False, sections=None, wrap_fixed=True):
    marks = [[[] for _ in headers] for _ in rows]
    for column, directions in (ranking or {}).items():
        if len(rows) < 3:
            continue
        values = [[float(part) for part in row[column].split("/")] for row in rows]
        for part, direction in enumerate(directions):
            ordered = sorted({value[part] for value in values}, reverse=direction > 0)
            for i, value in enumerate(values):
                place = ordered.index(value[part])
                marks[i][column].append(("bold", "underline", "")[min(place, 2)])
    formatted = []
    for row, row_marks in zip(rows, marks):
        output = []
        for cell, styles in zip(row, row_marks):
            if not styles:
                output.append(r"\shortstack[l]{Fixed objective\\padding}" if wrap_fixed and cell == "Fixed objective padding" else cell)
                continue
            output.append("/".join(
                rf"\textbf{{{part}}}" if style == "bold" else
                rf"\underline{{{part}}}" if style == "underline" else part
                for part, style in zip(cell.split("/"), styles)))
        formatted.append(output)
    env = "table*" if wide else "table"
    tabular = "tabular*" if fill_width else "tabular"
    opening = (rf"\begin{{tabular*}}{{\columnwidth}}{{@{{\extracolsep{{\fill}}}}{layout}@{{}}}}"
               if fill_width else rf"\begin{{tabular}}{{@{{}}{layout}@{{}}}}")
    tex = [rf"\begin{{{env}}}[!t]", r"\centering", rf"\caption{{\major{{{caption}}}}}",
           rf"\label{{tab:{key}}}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
           opening, r"\toprule",
           " & ".join(headers) + r" \\", r"\midrule"]
    for index, row in enumerate(formatted):
        if sections and index in sections:
            if index:
                tex.append(r"\midrule")
            tex.append(r"\multicolumn{%d}{@{}l}{\textit{%s}} \\" % (len(headers), sections[index]))
        tex.append(" & ".join(row) + r" \\")
    tex += [r"\bottomrule", rf"\end{{{tabular}}}", rf"\end{{{env}}}", ""]
    (PAPER / "tables" / (key + ".tex")).write_text("\n".join(tex), encoding="utf-8")
    WORD[key] = dict(caption=caption, headers=headers, rows=rows, marks=marks,
                     sections=sections or {})


def make_tables():
    pct = r"\%"
    keys = (*Config.TRAIN_TYPES, "crawler")
    types = [Config.TYPES[k] for k in keys]
    from dataclasses import replace
    types += [
        replace(types[1], name="Loaded carrier", radius=1.5, max_speed=1.8, max_accel=.7,
                max_decel=.8, latency=.45),
        replace(types[3], name="Delayed shuttle", max_speed=2.8, max_accel=1.4, max_decel=1.6, latency=.55),
    ]
    table("capability", "Vehicle capabilities (SI units)",
          ["Vehicle", "$r$", r"$\bar v$", r"$\bar a$", r"$\bar b$", r"$\rho$", r"$\tau$", r"$\pi$"],
          [[t.name, f"{t.radius:.2f}", f"{t.max_speed:.1f}", f"{t.max_accel:.1f}",
            f"{t.max_decel:.1f}", f"{t.sense_radius:.1f}", f"{t.latency:.2f}", f"{t.priority_bias:.2f}"]
           for t in types], "lccccccc")
    calibration = json.loads((Path(__file__).parent / "baselines/calibration.json").read_text())
    fixed = {
        "RVC-NMPC": ("CUDA target lattice", "68 targets; H=16; reciprocal slack"),
        "Multi-Prio": ("CUDA sequential rollouts", "68 targets; 3 execution orders"),
        "GCBF+": ("Frozen released actor", "DoubleIntegrator; zero-shot adaptation"),
        "HO-MPC": ("CUDA lexicographic lattice", "68 targets; hierarchy tolerance 1e-7"),
        "MGR": ("Circulation + boundary QP", "16-sided input polygon; feasibility 3e-7"),
        "VO-CBF": ("Boundary QP + hinge slack", "4 slack updates; 16-sided polygon"),
        "RA-CVaR": ("CUDA lattice + tail selection", "32 directions; 4 tail fractions; H=16"),
        "C2U-MPPI": ("CUDA path-integral scoring", r"96 samples; 9 sigma points; 99\% level"),
        "UA-MPPI": ("CUDA uncertainty-aware MPPI", r"96 samples; 9 sigma points; 99\% level"),
    }
    table("baselineconfig", "Final baseline configurations on the common actuation and observation protocol",
          ["Controller", "Implementation / inference", "Factor", "Fixed configuration"],
          [[m, fixed[m][0], f"{calibration[m]:g}" if m in calibration else "N/A",fixed[m][1]] for m in CORE[1:]],
          "llcl", wide=True)
    hero = data("main")
    rows = []
    for method in CORE:
        r = data("main", method)
        rows.append([method, f"{mean(r,'collision_rate',100):.1f}",
                     f"{values(r,'arrival_times').mean():.1f}"])
    table("main", "Collision flags and task times in the 12-vehicle nominal benchmark",
          ["Controller", f"CR ({pct})", "RMT (s)"], rows, "lcc", ranking={1: (-1,), 2: (-1,)})
    rows = []
    for n in (8, 12, 20):
        a = data("scale", count=n)
        rows.append([str(n), f"{np.pi*22**2*n/12:.0f}", f"{a[0]['steps']*Config.DT:.2f}",
                     "/".join(f"{x:.1f}" for x in timing(latency_data(count=n))[1:])])
    table("scale", "Layout scaling and measured CROS-MPC controller latency",
          ["$N$", r"m$^2$", "Deadline (s)", "P95/P99/Max (ms)"], rows, "cccc")
    rows = []
    for method in CORE:
        r = data("open", method, "open", 16)
        rows.append([method, f"{mean(r,'collision_rate',100):.1f}", f"{mean(r,'min_clearance'):.2f}"])
    table("open", "Collision flags and minimum clearance under changes in team membership",
          ["Controller", f"CR ({pct})", "MC (m)"], rows, "lcc", ranking={1: (-1,), 2: (1,)})
    rows = []
    for condition in STRESSES:
        a, b = (data("stress", m, condition) for m in (CORE[0], "Fixed objective padding"))
        audits = [audit(a, h) for h in (1, Config.HORIZON)]
        rows.append([condition.title(),
                     f"{mean(a,'fallback_rate',100):.2f}/{mean(b,'fallback_rate',100):.2f}",
                     " / ".join(f"{miss} of {len(e):,}" for e,_,miss in audits),
                     "/".join(f"{100*under/len(e):.1f}" for e,under,_ in audits)])
    table("stress", "Stress audit. Recovery rates list CROS-MPC / Fixed objective padding; both forecast columns list one-step / sixteen-step statistics",
          ["Condition",r"\shortstack{Recovery\\rate (\%)}","Bound misses / tested",f"Over pad ({pct})"],
          rows, "lccc")
    rows = []
    for m in (CORE[0], *ABLATIONS):
        nominal = [ablation_mean(m, "nominal", field, factor)
                   for field, factor in (("success_rate", 100), ("collision_rate", 100), ("min_clearance", 1))]
        combined = [ablation_mean(m, "combined", field, factor)
                    for field, factor in (("success_rate", 100), ("collision_rate", 100), ("min_clearance", 1))]
        rows.append([m, f"{nominal[0]:.1f}/{combined[0]:.1f}",
                     f"{nominal[1]:.1f}/{combined[1]:.1f}",
                     f"{nominal[2]:.2f}/{combined[2]:.2f}"])
    table("ablation", "Component ablations (nominal / combined stress)",
          ["Controller", f"SR ({pct})", f"CR ({pct})", "MC (m)"], rows, "lccc",
          ranking={1: (1, 1), 2: (-1, -1), 3: (1, 1)}, fill_width=True, wrap_fixed=False)
    rows = []
    for feature, r in [("None", hero), *((f.title(), data("roles", "No " + f)) for f in FEATURES)]:
        rows.append([feature, f"{mean(r,'min_clearance'):.2f}", f"{values(r,'arrival_times').mean():.1f}",
                     f"{100*values(r,'pair_changes').sum()/max(1, values(r,'pair_repeats').sum()):.2f}"])
    table("roles", "Task time, clearance and temporal rank changes in the role leave-one-out study",
          ["Omitted", "MC (m)", "RMT (s)", f"Order flips ({pct})"], rows, "lccc",
          ranking={1: (1,), 2: (-1,)})
    rows = []
    for gain, label in GAINS:
        for scale in (.5, 1.5):
            r = gain_data(gain, scale)
            rows.append([label, f"{scale:g}", f"{mean(r,'success_rate',100):.1f}",
                         f"{mean(r,'collision_rate',100):.1f}",
                         f"{mean(r,'fallback_rate',100):.2f}"])
    table("gains", "One-at-a-time gain perturbations under combined stress",
          ["Gain","Factor",f"SR ({pct})",f"CR ({pct})",r"\shortstack{Recovery\\rate (\%)}"], rows, "lcccc",
          ranking={2: (1,), 3: (-1,), 4: (-1,)})
    rows = []
    for m in (*CORE, *WAREHOUSE_VARIANTS):
        r = data("mujoco", m, "warehouse", 8)
        rows.append([m, f"{mean(r,'success',100):.1f}", f"{mean(r,'robot_contact',100):.1f}",
                     f"{mean(r,'wall_contact',100):.1f}", f"{mean(r,'clearance'):.2f}",
                     f"{mean(r,'wall_clearance'):.2f}"])
    table("mujoco", "MuJoCo Warp warehouse trials across eight paired layouts",
          ["Controller",f"SR ({pct})",r"\shortstack{V-contact\\(\%)}",r"\shortstack{R-contact\\(\%)}","MC (m)","RC (m)"], rows, "lccccc",
          ranking={1: (1,), 2: (-1,), 3: (-1,), 4: (1,), 5: (1,)},
          fill_width=True, sections={0:"Baseline comparison",len(CORE):"Component ablations"},
          wrap_fixed=False)
    audits = final_audits()
    rows = []
    for count, condition in AUDIT_CONDITIONS:
        selected = [r for r in audits if (r["count"],r["scenario"]) == (count,condition)]
        plans=sum(r["plans"] for r in selected)
        events=[e for r in selected for e in r["recovery_events"]]
        screened=sum(e["screened"] for e in events)
        rows.append([f"{count}, {condition}",f"{plans:,}",str(len(events)),str(screened),
                     str(len(events)-screened),f"{100*(len(events)-screened)/plans:.3f}"])
    table("recovery", "CROS-MPC recovery audit over 16 layouts per condition. Counts are pooled vehicle plans; U denotes executed commands failing the strict first-step screen",
          [r"\shortstack[l]{Fleet,\\condition}","Plans","Recovery","Screened","U",r"\shortstack{U/plans\\(\%)}"],
          rows,"lrrrrr",fill_width=True)
    rows = []
    for method in OCCLUSION_METHODS:
        r = data("mujoco", method, "occlusion", 8)
        hidden = values(r, "blocked_links").sum()
        sensed = hidden + values(r, "visible_links").sum()
        rows.append([method, f"{mean(r,'success',100):.1f}", f"{mean(r,'clearance'):.2f}",
                     f"{100*hidden/max(sensed,1):.2f}", str(values(r,"coverage_gaps").sum())])
    table("occlusion", "Visibility sensitivity in eight paired warehouse layouts",
          ["Controller", f"SR ({pct})", "MC (m)", f"Hidden ({pct})", "Gaps"], rows, "lcccc",
          ranking={1: (1,), 2: (1,)}, fill_width=True, wrap_fixed=False)


def panel(ax, label):
    ax.set_title(label, loc="left", pad=9, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(alpha=.2, linewidth=.7)


def export(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=.055)
    plt.close(fig)


def plot_fixed():
    fig, axes = plt.subplots(1, 3, figsize=(15.7, 4.45),
                             gridspec_kw={"width_ratios":[1.05, 1, 1.35], "wspace":.42})
    fig.subplots_adjust(bottom=.28)
    ax = axes[0]
    panel(ax, "(a) Completion–clearance trade-off")
    ax.axvline(0, color="#666666", linestyle="--", linewidth=1)
    markers = ("o","v","s","^","D","X","P","p","h",">")
    for m, marker in zip(CORE, markers):
        r = data("main", m)
        x, xl, xu = interval(values(r, "min_clearance"))
        y, yl, yu = interval(100*values(r,"success_rate"))
        ax.errorbar(x, y, xerr=[[x-xl],[xu-x]], yerr=[[y-max(0,yl)],[min(100,yu)-y]],
                    color=COLORS[m], fmt=marker, ms=8, elinewidth=1.1, capsize=2,
                    markeredgecolor="#252525", markeredgewidth=.45, label=m)
    ax.set(xlabel="Mean minimum clearance (m) ↑", ylabel="Completion (%) ↑", ylim=(0,105))
    ax = axes[1]
    panel(ax, "(b) Episode clearance distribution")
    ordered = sorted(CORE, key=lambda m:mean(data("main", m),"min_clearance"))
    boxes = ax.boxplot([values(data("main", m), "min_clearance") for m in ordered],
                       vert=False, patch_artist=True, widths=.72, flierprops={"markersize":3})
    for box, m in zip(boxes["boxes"], ordered):
        box.set(facecolor=COLORS[m], alpha=.8, linewidth=.7)
    for line in boxes["medians"]:
        line.set(color="#262626", linewidth=1.2)
    ax.set_yticks(range(1,len(ordered)+1), ordered, rotation=12)
    ax.axvline(0, color="#666666", linestyle="--", linewidth=1)
    ax.set(xlabel="Minimum clearance (m) ↑")
    ax = axes[2]
    panel(ax, "(c) Paired layout outcomes")
    hero = data("main")
    outcome_colors = ("#007FFF", "#dedede", COLORS[CORE[0]])
    for y, m in enumerate(CORE[:0:-1], 1):
        delta = 100 * difference(hero, data("main", m))
        parts = 100 * np.array([(delta < -1e-7).mean(), (abs(delta) <= 1e-7).mean(),
                               (delta > 1e-7).mean()])
        left = 0.
        for width, color in zip(parts, outcome_colors):
            ax.barh(y, width, left=left, height=.63, color=color, edgecolor="white", linewidth=.45)
            left += width
        ax.text(102, y, ci(delta, factor=1).replace("-", "−"), va="center", fontsize=8.5)
    ax.set(yticks=range(1,len(CORE)), yticklabels=CORE[:0:-1], xlim=(0,150), ylim=(.5,10.2),
           xticks=(0,25,50,75,100), xlabel="Share of paired layouts (%)")
    ax.text(102, 9.75, "Gap [95% CI], pp", fontsize=9, va="center", fontweight="bold")
    ax.legend(handles=[Patch(facecolor=c, label=label) for c, label in zip(outcome_colors, ("Loss", "Tie", "Win"))],
              frameon=False, loc="upper left", bbox_to_anchor=(0,.975), ncol=3,
              fontsize=8.6, handlelength=.9, columnspacing=.8, borderaxespad=0)
    ax.tick_params(axis="y", labelrotation=12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5,.014),
               ncol=5, frameon=False, fontsize=12.5, handletextpad=.4, columnspacing=1.2)
    export(fig, "fixed_benchmark")


def plot_scale():
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.6),
                             gridspec_kw={"width_ratios": [1, 1.06, 1.16], "wspace": .40})
    fig.subplots_adjust(bottom=.285)
    markers = ("o", "v", "s", "^", "D", "X", "P", "p", "h", ">")
    sizes = np.asarray([8, 12, 20])
    ax = axes[0]
    panel(ax, "(a) Completion with fleet size")
    for index in reversed(range(len(CORE))):
        method = CORE[index]
        triples = np.array([interval(100 * values(data("scale", method, count=n), "success_rate"))
                            for n in sizes])
        y, lo, hi = triples.T
        lower, upper = y - np.maximum(lo, 0), np.minimum(hi, 100) - y
        x = sizes + .23 * (index - 4.5)
        ax.errorbar(x, y, yerr=(lower, upper), color=COLORS[method], marker=markers[index],
                    ms=6.5, lw=2.3 if index == 0 else 1.25, elinewidth=.75, capsize=1.7,
                    markeredgecolor="#222222", markeredgewidth=.36, zorder=6 if index == 0 else 3)
    ax.set(xticks=sizes, xlabel="Fleet size", ylabel="Completion (%) ↑", ylim=(0, 105))
    ax = axes[1]
    panel(ax, "(b) Why tasks fail at 20 vehicles")
    for i, method in enumerate(CORE):
        r = data("scale", method, count=20)
        cr = mean(r, "collision_rate", 100)
        incomplete = max(0., 100 - mean(r, "success_rate", 100) - cr)
        c = COLORS[method]
        ax.plot([-cr, incomplete], [i, i], color=c, lw=2.0, alpha=.77)
        ax.scatter(-cr, i - .10, marker="x", color=c, s=45, linewidth=1.6, zorder=4)
        ax.scatter(incomplete, i + .10, marker="o", facecolor="white", edgecolor=c, s=33, zorder=3)
    ax.axvline(0, color="#606060", ls="--", lw=.85)
    ax.set(yticks=range(len(CORE)), yticklabels=CORE, ylim=(9.55, -.55),
           xlabel="Collision-flagged ←   %   → unfinished")
    ax.tick_params(axis="y", labelrotation=10)
    ax.xaxis.set_major_formatter(lambda x, _: f"{abs(x):.0f}")
    ax = axes[2]
    panel(ax, "(c) Open-team outcomes")
    ax.set(xlim=(0, 115), ylim=(9.55, -.55), yticks=range(len(CORE)), yticklabels=CORE,
           xticks=(0, 20, 40, 60, 80, 100), xlabel="Completion (%) ↑")
    ax.tick_params(axis="y", labelleft=False, length=0)
    ax.text(109, -.70, "Admitted", ha="center", fontsize=11.5, color="#404040")
    for i, method in enumerate(CORE):
        r = data("open", method, "open", 16)
        y, lo, hi = interval(100 * values(r, "success_rate"))
        ax.errorbar(y, i, xerr=[[y - max(lo, 0)], [min(hi, 100) - y]], fmt=markers[i],
                    color=COLORS[method], ms=6.7, markeredgecolor="#222222", markeredgewidth=.4,
                    lw=1.7, capsize=2.4)
        ax.text(109, i, f"{mean(r, 'admitted') - 12:.2f}", ha="center", va="center", fontsize=11.5)
    ax.axvline(100, color="#dedede", lw=.8)
    legend = [Line2D([], [], color=COLORS[m], marker=marker, lw=1.35, markersize=6, label=m)
              for m, marker in zip(CORE, markers)]
    fig.legend(handles=legend, ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(.5, .018),
               handlelength=1.5, columnspacing=1.12, fontsize=12.5)
    open_position = axes[2].get_position()
    open_shift = .055
    axes[2].set_position([open_position.x0 - open_shift, open_position.y0,
                          open_position.width + open_shift, open_position.height])
    export(fig, "scale_open")


def plot_robustness():
    fig, axes = plt.subplots(1, 2, figsize=(6.45, 3.22), gridspec_kw={"wspace": .37})
    fig.subplots_adjust(left=.105, right=.975, bottom=.18, top=.89)
    ax = axes[0]
    panel(ax, "(a) Forecast error")
    qs = np.r_[np.linspace(0,.95,96), .97,.98,.99,1.]
    for condition,color in zip(STRESSES, (COLORS[CORE[1]], COLORS[CORE[2]], COLORS[CORE[3]], COLORS[CORE[0]])):
        records = data("stress", condition=condition)
        for h, style in ((1,"--"),(16,"-")):
            errors, _, _ = audit(records, h)
            ax.plot(100*qs, np.quantile(errors, qs), style, color=color, lw=1.8,
                    label=condition.capitalize() if h==16 else None)
    ax.set(xlabel="Percentile", ylabel="CV error (m) ↓", xlim=(0,100), xticks=(0,25,50,75,100))
    ax.legend(frameon=False, fontsize=10.1, loc="upper left", ncol=1, handlelength=1.2,
              labelspacing=.27, borderaxespad=.15)
    ax = axes[1]
    ax.set_title("(b) Clearance change", loc="left", pad=9, fontweight="bold")
    base = mean(data("gains", condition="combined"), "min_clearance")
    delta = np.array([[mean(gain_data(g, scale), "min_clearance") - base
                       for scale in (.5,1.5)] for g,_ in GAINS])
    limit = max(.01, np.abs(delta).max())
    colors = LinearSegmentedColormap.from_list("gain_delta", ["#007FFF","#FFFFFF","#FF4F4F"])
    ax.imshow(delta, cmap=colors, norm=TwoSlopeNorm(0, vmin=-limit, vmax=limit), aspect="auto")
    for (row, col), value in np.ndenumerate(delta):
        ax.text(col, row, f"{100*value:+.1f}".replace("-", "−"), ha="center", va="center",
                fontsize=12, color="#161616")
    ax.set(xticks=(0,1), xticklabels=("0.5×","1.5×"), yticks=range(len(GAINS)),
           yticklabels=[label for _, label in GAINS], xlabel="Gain multiplier")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    export(fig, "robustness")



AUDIT_CONDITIONS = ((12,"nominal"),(8,"nominal"),(20,"nominal"),(16,"open"),
                    *((12,x) for x in ("weak brakes","delay","disturbed","combined")))


def final_audits():
    rows=json.loads((RESULTS/"final_audit.json").read_text(encoding="utf-8"))
    if len(rows)!=128 or not all(r["original_metrics_match"] for r in rows):
        raise ValueError("Incomplete or changed strict-screen audit")
    return rows


def result_text():
    hero = data("main")
    benchmark = max(CORE[1:], key=lambda m: mean(data("main", m), "success_rate"))
    comparison = data("main", benchmark)
    large = data("scale", count=20)
    large_timing = timing(latency_data(count=20))
    timing_rows = data("latency_density", count=20)
    degree = np.concatenate([r["max_degree"] for r in timing_rows])
    times = np.concatenate([r["wall_ms"] for r in timing_rows])
    sparse, dense = times[degree <= 4], times[degree >= 12]
    opened = data("open", condition="open", count=16)
    rival = max(CORE[1:], key=lambda m: mean(data("open", m, "open", 16), "success_rate"))
    rival_open = data("open", rival, "open", 16)
    pairs, flips = (values(opened, key).sum() for key in ("pair_repeats", "pair_changes"))
    combo = data("stress", condition="combined")
    audit_all = [audit(data("stress", condition=s), h) for s in STRESSES for h in (1, 16)]
    e1, e16 = (audit(combo, h)[0] for h in (1, 16))
    nominal_omission = max(FEATURES, key=lambda f: mean(data("roles", "No " + f), "min_clearance"))
    gain_range = [mean(gain_data(g, s), "success_rate", 100)
                  for g, _ in GAINS for s in (.5, 1.5)]
    warehouse = data("mujoco", condition="warehouse", count=8)
    warehouse_rival = max(CORE[1:], key=lambda m: (mean(data("mujoco",m,"warehouse",8),"success"),
                                                  mean(data("mujoco",m,"warehouse",8),"clearance")))
    rival_warehouse = data("mujoco", warehouse_rival, "warehouse", 8)
    warehouse_fixed = data("mujoco", "Fixed objective padding", "warehouse", 8)
    frame = json.loads((WAREHOUSE / "warehouse_frame.json").read_text(encoding="utf-8"))
    own_motion = frame["panels"][CORE[0]]["observation"]
    braking_motion = frame["panels"]["RVC-NMPC"]["observation"]
    main_clear = mean(hero, "min_clearance")
    continuation = data("ablation", "No continuation", "combined")
    fixed_tube = data("ablation", "Fixed objective padding", "combined")
    no_preview = data("ablation", "No preview", "combined")
    count_20_flags = mean(data("scale", benchmark, count=20), "collision_rate", 100)

    warehouse_no_wait = data("mujoco", "No waiting", "warehouse", 8)
    audits=final_audits()
    unscreened=[(r,e) for r in audits for e in r["recovery_events"] if not e["screened"]]
    unscreened_agents={(r["count"],r["scenario"],r["seed"],e["agent"]):e for r,e in unscreened}
    recovery_outcomes = summarize_recovery()["final_categories"]
    admissions=[e for r in audits if r["scenario"]=="open" for e in r["admission_events"]]
    admission_counts=[sum(e["request_step"]==step for e in admissions) for step in (45,49,53,57)]
    admission_min=min(e["minimum_clearance"] for e in admissions if e["minimum_clearance"] is not None)
    stopping_min=min(e["stopping_margin"] for e in admissions if e["stopping_margin"] is not None)
    after_min=min(e["next_step_clearance"] for e in admissions if e["next_step_clearance"] is not None)
    no_rack=data("mujoco","No rack cost","warehouse",8)
    no_lane=data("mujoco","No lane cost","warehouse",8)
    paired_mc=values(warehouse,"clearance")-values(rival_warehouse,"clearance")
    macros = {
        "admissionresults": (
            rf"Across the 16 CROS-MPC layouts, the four requests were admitted in {', '.join(map(str,admission_counts))} layouts, respectively. "
            rf"Minimum admission clearance was {admission_min:.2f}~m, with minimum excess {stopping_min:.2f}~m above the stopping-distance gate. "
            rf"The minimum clearance one sample after admission was {after_min:.2f}~m across the admitted requests. "
            r"Because the gate postpones requests that violate its reserve, these runs examine accepted encounters rather than immediate entry into an already unsafe gap."),
        "recoveryresults": (
            r"Table~\ref{tab:recovery} separates screened recovery from executed full-grid commands that fail the first-step test, using pooled vehicle-plan counts. "
            rf"Across {sum(r['plans'] for r in audits):,} plans, {sum(r['fallbacks'] for r in audits):,} recoveries comprised "
            rf"{sum(e['screened'] for r in audits for e in r['recovery_events'])} screened "
            rf"({100*sum(e['screened'] for r in audits for e in r['recovery_events'])/sum(r['fallbacks'] for r in audits):.1f}\%) "
            rf"and {len(unscreened)} unscreened ({100*len(unscreened)/sum(r['fallbacks'] for r in audits):.1f}\%) commands, with percentages referenced to recovery invocations. "
            rf"Unscreened invocations produced {sum(e['next_flag'] for _,e in unscreened):,} next-sample flags ({100*sum(e['next_flag'] for _,e in unscreened)/len(unscreened):.1f}\% of unscreened executions), "
            rf"with minimum next-sample clearance {min(e['next_clearance'] for _,e in unscreened if e['next_clearance'] is not None):.2f}~m. "
            rf"They involved {len(unscreened_agents)} distinct layout-vehicle instances, of which {sum(e['agent_flagged_by_end'] for e in unscreened_agents.values())} were flagged by episode end "
            rf"and {sum(e['task_completed_without_flag'] for e in unscreened_agents.values())} completed without a flag. "
            rf"The other {recovery_outcomes['withdrawn_unflagged_before_completion'] + recovery_outcomes['unfinished_unflagged_at_deadline']} remained unflagged: "
            rf"{recovery_outcomes['withdrawn_unflagged_before_completion']} withdrew before completion and "
            rf"{recovery_outcomes['unfinished_unflagged_at_deadline']} was unfinished at the deadline. "
            r"These empirical outcomes describe the recovery branch, whose unscreened commands remain outside Theorem~\ref{thm:one_step}."),
        "warehouseframe": f"{frame['time_s']:.2f}",
        "summaryresults": (
            rf"Across 16 paired planar simulation layouts, CROS-MPC achieved {mean(hero,'success_rate',100):.1f}\% completion without sampled collision flags, "
            rf"compared with {mean(comparison,'success_rate',100):.1f}\% for the highest-completion baseline. "
            rf"Across eight MuJoCo Warp warehouse layouts, {mean(warehouse,'success',100):.1f}\% of tasks completed without recorded vehicle or rack contacts."),
        "fixedresults": (
            rf"CROS-MPC achieved {rate(hero)}\% SR with mean minimum clearance {main_clear:.2f}~m, as summarized in Fig.~\ref{{fig:fixed}}(a). "
            rf"The highest baseline completion was {rate(comparison)}\% for {benchmark}, with paired SR difference "
            rf"(CROS-MPC minus {benchmark}) {ci(difference(hero,comparison))}~pp in panel (c). "
            r"Because that interval includes zero, the paired layouts do not establish a completion advantage over this baseline. "
            r"Panel (b) exposes episode-level clearance variation, while Table~\ref{tab:main} complements completion with sampled collision flags and restricted task time."),
        "scaleresults": (
            rf"Across the ten-controller fleet-size comparison in Fig.~\ref{{fig:scaleopen}}(a), CROS-MPC retained {rate(large)}\% SR at $N=20$. "
            rf"Panel (b) distinguishes collision flags from unfinished unflagged tasks, with {count_20_flags:.1f}\% flagged for {benchmark}. "
            rf"On the evaluated desktop GPU, Table~\ref{{tab:scale}} gives a 20-vehicle P99 fleet-update latency of {large_timing[2]:.1f}~ms and maximum {large_timing[3]:.1f}~ms. "
            r"Both remained below the 150~ms sampling period, while embedded execution and end-to-end timing require separate validation."),
        "densityresults": (
            rf"The instrumented repeat reached maximum sensed degree {degree.max()}, allowing latency to be compared across observed neighborhood loads. "
            rf"P99 fleet-update latency was {np.percentile(sparse,99):.1f}~ms over {len(sparse):,} updates with degree at most four, "
            rf"versus {np.percentile(dense,99):.1f}~ms over {len(dense):,} updates with degree at least twelve."),
        "openresults": (
            rf"Under changing membership, CROS-MPC achieved {rate(opened)}\% SR, with paired difference {ci(difference(opened,rival_open))}~pp from {rival} in Fig.~\ref{{fig:scaleopen}}(c). "
            r"This interval does not distinguish their completion rates, whereas the admission annotations connect outcomes to entry near the conflict region. "
            rf"Table~\ref{{tab:open}} reports sampled collision-flag rates of {mean(opened,'collision_rate',100):.1f}\% for CROS-MPC and {mean(rival_open,'collision_rate',100):.1f}\% for {rival}. "
            rf"Recovery occurred in {mean(opened,'fallback_rate',100):.2f}\% of plans, characterizing how often normal candidate selection was unavailable. "
            rf"Across {pairs:,} persisting reciprocal pair-samples, {flips:,} ({100*flips/max(1,pairs):.2f}\%) reversed order between updates, "
            r"quantifying temporal preference changes beyond the within-epoch result."),
        "stressresults": (
            rf"Under combined stress, the 95th-percentile constant-velocity forecast error reached {np.percentile(e1,95):.2f}~m at one step and {np.percentile(e16,95):.2f}~m at sixteen steps. "
            r"Fig.~\ref{fig:robust}(a) shows the error quantiles, whereas Table~\ref{tab:stress} compares realized errors with analytical bounds and objective padding. "
            r"Over pad compares $\|p_j(k+\ell)-\hat p_j^\ell\|$ with the issuing planner's padding $m_{ij}-r_i-r_j$ over valid directed predictions. "
            r"Validity requires a recorded future state and active predicted neighbor; each horizon's percentage divides strict exceedances, excluding equality, by its full tested count. "
            rf"None of {sum(len(e) for e,_,_ in audit_all):,} audited predictions exceeded the analytical bound, "
            r"although longer-horizon padding exceedances confirm that the objective margin alone does not guarantee separation along the entire predicted trajectory."),
        "ablationresults": (
            rf"In Table~\ref{{tab:ablation}}, CROS-MPC attained nominal MC of {ablation_mean(CORE[0],'nominal','min_clearance'):.2f}~m, "
            rf"exceeding {ablation_mean('No preview','nominal','min_clearance'):.2f}~m without lateral preview, while both retained 100.0\% SR. "
            rf"Under combined stress, disabling nominal continuation reduced SR to {mean(continuation,'success_rate',100):.1f}\%, "
            rf"whereas removing lateral preview retained {mean(no_preview,'success_rate',100):.1f}\% because the stopping-time condition suppresses lateral shifts. "
            rf"Paired SR differences from fixed objective padding and disabled continuation were {ci(difference(combo,fixed_tube))} and {ci(difference(combo,continuation))}~pp, respectively. "
            r"Whereas score-feature omissions preserved nominal completion, Table~\ref{tab:roles} reports their effects on clearance, task time, and temporal rank changes. "
            rf"Within that study, omitting {nominal_omission} yielded MC of {mean(data('roles','No '+nominal_omission),'min_clearance'):.2f}~m, "
            rf"compared with {main_clear:.2f}~m for the complete score, illustrating a component-level clearance trade-off."),
        "gainresults": (
            rf"Individual gain perturbations produced SRs spanning {min(gain_range):.1f}--{max(gain_range):.1f}\%, with recovery frequencies reported in Table~\ref{{tab:gains}}. "
            r"Fig.~\ref{fig:robust}(b) isolates clearance changes around the default, while every perturbation retains the same analytical first-step screen."),
        "mujocoresults": (
            rf"CROS-MPC and {warehouse_rival} both achieved {mean(warehouse,'success',100):.1f}\% contact-free completion, with mean minimum clearances "
            rf"of {mean(warehouse,'clearance'):.2f} and {mean(rival_warehouse,'clearance'):.2f}~m in Table~\ref{{tab:mujoco}}. "
            rf"Fixed objective padding completed {mean(warehouse_fixed,'success',100):.1f}\% of tasks while retaining {mean(warehouse_fixed,'clearance'):.2f}~m clearance, "
            r"exposing the completion--clearance trade-off under the shared first-step test. "
            rf"Disabling waiting-dependent risk adjustment retained {mean(warehouse_no_wait,'success',100):.1f}\% completion and {mean(warehouse_no_wait,'clearance'):.2f}~m clearance, "
            r"so this waiting adjustment showed no completion contribution in these layouts. "
            rf"Removing the rack cost retained {mean(no_rack,'success',100):.1f}\% completion, whereas removing the lane penalty reduced completion to {mean(no_lane,'success',100):.1f}\%. "
            rf"The paired MC difference from {warehouse_rival} was {ci(paired_mc,factor=1,digits=2)}~m, based on eight matched warehouse layouts. "
            r"The warehouse results therefore characterize the full configured controller, including the rack and lane objectives isolated by these omissions. "
            r"Fig.~\ref{fig:mujoco}(a)--(j) uses a shared frame selected above 90\% of peak pooled junction occupancy, "
            r"maximizing the number of controllers with footprint gaps below $0.30$~m. "
            rf"The annotated CROS-MPC AMR slowed from {own_motion['speed_before']:.2f} to {own_motion['speed_after']:.2f}~m/s, "
            rf"whereas the RVC-NMPC microcar slowed from {braking_motion['speed_before']:.2f} to {braking_motion['speed_after']:.2f}~m/s near a conflict. "
            r"Other callouts locate waiting, close crossing, and outbound motion; panels (k) and (l) connect these decisions to clearance histories and shared packet ages."),
        "occlusionresults": (
            r"Table~\ref{tab:occlusion} reports a visibility diagnostic that removes an in-range directed link when the center-to-center segment intersects a rack footprint. "
            r"Hidden denotes the removed-link share, whereas Gaps counts potential-approach pair-samples without an observed direction under \eqref{eq:approach}. "
            r"Visibility filtering did not change the reported completion rates, while zero coverage gaps locate the observed occlusions outside the potential-approach set. "
            r"These layouts therefore examine noncritical visibility losses, without establishing separation when occlusion removes every observation of a potential-approach pair."),
    }
    manuscript_path = PAPER / "paper.tex"
    source = manuscript_path.read_bytes().decode("utf-8")
    start_marker = "% BEGIN EXPERIMENT RESULT MACROS"
    end_marker = "% END EXPERIMENT RESULT MACROS"
    if source.count(start_marker) != 1 or source.count(end_marker) != 1:
        raise ValueError("The manuscript must contain one experiment-result macro block.")
    start = source.index(start_marker) + len(start_marker)
    end = source.index(end_marker, start)
    newline = "\r\n" if "\r\n" in source else "\n"
    definitions = newline.join(r"\newcommand{\%s}{%s}" % (key, value) for key, value in macros.items())
    updated = source[:start] + newline + definitions + newline + source[end:]
    manuscript_path.write_bytes(updated.encode("utf-8"))
    return macros


def main():
    load()
    plt.rcParams.update({"font.family":"Times New Roman", "font.size":14, "axes.labelsize":15,
                         "axes.titlesize":15, "pdf.fonttype":42})
    make_tables()
    plot_fixed()
    plot_scale()
    plot_robustness()
    shutil.copyfile(WAREHOUSE/"mujoco_warehouse.pdf", FIGURES/"mujoco_warehouse.pdf")
    macros = result_text()
    (RESULTS/"paper_values.json").write_text(json.dumps(dict(tables=WORD,results=macros), indent=2),
                                             encoding="utf-8")


if __name__ == "__main__":
    main()
