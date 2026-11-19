"""Reproduce the paired planar experiments and preserve episode-level evidence."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
import re

import numpy as np
from scipy.stats import t as student_t

from config import Config
from controllers import NominalTracking, RepulsionDMPC
from envs import HeterogeneousFleetEnv
from metrics import episode_metrics
from revised import Design, SampledMPC, cv_bound
from baselines import METHODS as RECENT_METHODS, build_baseline, canonical_method
from cuda_planning import device_name

SEEDS = (1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049,
         1051, 1061, 1063, 1069, 1087, 1091, 1093, 1097)
OUTPUT = Path(__file__).parent / "results" / "cuda_evaluation"
CALIBRATION = Path(__file__).parent / "baselines" / "calibration.json"
CALIBRATED_METHODS = tuple(m for m in RECENT_METHODS if m not in ("Multi-Prio", "HO-MPC"))
DEVELOPMENT = ((211, "nominal"), (307, "nominal"), (419, "combined"), (503, "combined"))
FACTORS = (.5, 1.0, 2.0)
DESIGNS = {
    "CROS-MPC": Design(),
    "No roles": Design(role="none"),
    "Fixed objective padding": Design(adaptive=False),
    "Class priority": Design(role="class"),
    "Fixed-margin MPC": Design(role="none", adaptive=False),
    "No continuation": Design(continuation=False),
    "No preview": Design(detour_gain=0),
    "No waiting": Design(waiting_release=False),
    "No rack cost": Design(rack_weight=0.0),
    "No lane cost": Design(lane_weight=0.0),
}
FEATURES = ("braking", "urgency", "speed", "class", "density")
GROUPS = ("main", "scale", "open", "stress", "ablation", "roles", "gains", "objective_gains")
COVERAGE_GROUPS = ("scale_coverage", "open_coverage")


class Crossing(HeterogeneousFleetEnv):
    def __init__(self, count, seed, scenario):
        self.admission_events = []
        self.noise_bound = 0.20 if scenario in ("disturbed", "combined") else 0
        self.stale = scenario in ("delay", "combined", "open")
        self.scenario = scenario
        super().__init__(count, seed, scenario == "open", np.sqrt(count / 12))
        self.goals_array = super().goals()

    def _make_specs(self):
        specs = super()._make_specs()
        if self.scenario in ("weak brakes", "combined"):
            for spec in specs:
                spec.typ = replace(spec.typ, max_decel=0.65 * spec.typ.max_decel,
                                   max_accel=0.65 * spec.typ.max_accel)
        if self.open_team:
            entrants = sorted((s for s in specs if s.active_from), key=lambda s: s.active_from)
            nominal = Config.TYPES
            new_types = (
                nominal["crawler"],
                replace(nominal["forklift"], name="Loaded carrier", radius=1.5,
                        max_speed=1.8, max_accel=0.7, max_decel=0.8, latency=0.45),
                replace(nominal["microcar"], name="Delayed shuttle",
                        max_speed=2.8, max_accel=1.4, max_decel=1.6, latency=0.55),
            )
            for spec in specs:
                if spec.active_from == 0 and spec.type_key == "crawler":
                    spec.type_key, spec.typ = "amr", nominal["amr"]
            for index, spec in enumerate(entrants):
                spec.typ = new_types[index % len(new_types)]
                spec.type_key = spec.typ.name
                spec.active_from = (45, 49, 53, 57)[index]
                spec.start *= 0.25
        self.admitted = np.array([s.active_from == 0 for s in specs], dtype=bool)
        self.requested_activation = np.array([s.active_from for s in specs])
        return specs

    def active_mask(self):
        active = self.admitted & (~self.done)
        for i in np.flatnonzero((~self.admitted) & (self.requested_activation <= self.t)):
            others = np.flatnonzero(active)
            distances = np.linalg.norm(self.pos[others] - self.pos[i], axis=1)
            reserves = np.array([self.specs[i].typ.radius + self.specs[j].typ.radius
                                 + .6 + np.linalg.norm(self.vel[j])**2
                                 / (2 * min(self.specs[j].typ.max_accel, self.specs[j].typ.max_decel))
                                 for j in others])
            if np.all(distances >= reserves):
                if self.requested_activation[i] > 0:
                    radii = np.array([self.specs[i].typ.radius + self.specs[j].typ.radius for j in others])
                    self.admission_events.append(dict(agent=int(i), vehicle=self.specs[i].typ.name,
                        request_step=int(self.requested_activation[i]), admission_step=int(self.t),
                        minimum_clearance=float(np.min(distances-radii)) if len(others) else None,
                        stopping_margin=float(np.min(distances-reserves)) if len(others) else None,
                        next_step_clearance=None))
                self.admitted[i] = True
                self.specs[i].active_from = self.t
                active[i] = True
        for i, spec in enumerate(self.specs):
            if spec.active_until is not None and self.t >= spec.active_until:
                active[i] = False
        return active

    def goals(self):
        return self.goals_array

    def _update_status(self):
        # Preserve precisely the participants evaluated by the collision rule.
        self.evaluated_mask = self.active_mask().copy()
        super()._update_status()

    def observe(self, agent):
        spec = self.specs[agent]
        if not self.stale:
            return self.pos[agent], self.vel[agent], 0
        # The deterministic packet-age cycle depends on sender and sample.
        limit = int(np.ceil(spec.typ.latency / Config.DT))
        age = min((self.t + agent) % (limit + 1), self.t - spec.active_from)
        snapshot = self.history[self.t - age]
        return snapshot["pos"][agent], snapshot["vel"][agent], age

    def graph(self):
        active = self.active_mask()
        distances = np.linalg.norm(self.pos[:, None] - self.pos[None], axis=-1)
        mask = (distances <= np.array([t.sense_radius for t in self.types()])[:, None])
        mask &= active[:, None] & active
        np.fill_diagonal(mask, False)
        self.graph_snapshot = {i: np.flatnonzero(row).tolist() for i, row in enumerate(mask)}
        return self.graph_snapshot

    def disturbance(self, agent):
        # A deterministic seed/sample/ID field shared across controller variants.
        angle = (self.seed * 0.71 + self.t * 1.37 + agent * 2.41)
        return self.noise_bound * np.array([np.cos(angle), np.sin(angle)])


def controller(method, tuning=None):
    method = canonical_method(method)
    if method in RECENT_METHODS:
        if tuning is None:
            tuning = json.loads(CALIBRATION.read_text()).get(method, 1.0) if CALIBRATION.exists() else 1.0
        return build_baseline(method, tuning)
    if method == "Nominal tracking":
        return NominalTracking()
    if method == "Repulsion DMPC":
        return RepulsionDMPC()
    if method.startswith("No ") and method[3:] in FEATURES:
        return SampledMPC(Design(omit=FEATURES.index(method[3:])))
    if method.startswith(("0.5x ", "1.5x ")):
        multiplier, gain = method.split()
        return SampledMPC(replace(Design(), **{gain: getattr(Design(), gain) * float(multiplier[:-1])}))
    return SampledMPC(DESIGNS[method])


def tasks(group):
    if group == "main":
        return [(12, "nominal", m) for m in ("CROS-MPC", *RECENT_METHODS)]
    if group == "scale":
        return [(n, "nominal", m) for n in (8, 12, 20)
                for m in ("CROS-MPC", "RVC-NMPC", "Multi-Prio", "MGR")]
    if group == "latency":
        return [(n, "nominal", "CROS-MPC") for n in (8, 12, 20)] + [
            (20, "nominal", m) for m in ("RVC-NMPC", "Multi-Prio", "MGR")]
    if group == "latency_density":
        return [(20, "nominal", "CROS-MPC")]
    if group == "open":
        return [(16, "open", m) for m in ("CROS-MPC", "RVC-NMPC", "Multi-Prio", "MGR")]
    if group in COVERAGE_GROUPS:
        missing = [method for method in RECENT_METHODS if method not in ("RVC-NMPC", "Multi-Prio", "MGR")]
        if group == "open_coverage":
            return [(16, "open", method) for method in missing]
        return [(size, "nominal", method) for size in (8, 20) for method in missing]
    if group == "stress":
        return [(12, s, m) for s in ("weak brakes", "delay", "disturbed", "combined")
                for m in ("CROS-MPC", "Fixed objective padding", "RVC-NMPC", "Multi-Prio")]
    if group == "ablation":
        return [(12, s, m) for s in ("nominal", "combined")
                for m in ("CROS-MPC", "No roles", "Fixed objective padding", "No preview", "No continuation", "Class priority")]
    if group == "roles":
        return [(12, "nominal", m) for m in ("CROS-MPC", *("No " + f for f in FEATURES))]
    if group == "objective_gains":
        return [(12, "combined", f"{scale}x {g}")
                for g in ("base_margin", "risk_weight") for scale in (0.5, 1.5)]
    return [(12, "combined", m) for m in ("CROS-MPC", *(
        f"{scale}x {g}" for g in ("brake_gain", "age_gain", "density_gain") for scale in (0.5, 1.5)
    ))]


def episode(count, seed, scenario, method, tuning=None, audit_predictions=True):
    steps = round(Config.SIM_STEPS * np.sqrt(count / 12))
    env = Crossing(count, seed, scenario)
    ctrl = controller(method, tuning)
    ctrl.reset(env)
    env.sample_opportunities = []
    ctrl.act(env)
    ctrl.reset(env)
    durations, opportunities, risks, degrees = [], [], [], []
    command_log = []
    totals = {"plans": 0, "fallbacks": 0, "pair_changes": 0, "pair_repeats": 0}
    recovery_events = []
    previous = {}
    for _ in range(steps):
        if env.all_finished():
            break
        env.sample_opportunities = []
        begin = time.perf_counter()
        action = ctrl.act(env)
        durations.append(time.perf_counter() - begin)
        degrees.append(max(map(len, getattr(env, "graph_snapshot", {}).values()), default=0))
        command_log.append(action.tolist())
        if hasattr(ctrl, "plans"):
            totals["plans"] += ctrl.plans
            totals["fallbacks"] += ctrl.fallbacks
            scores = ctrl.last_roles.copy()
            risks.append(float(np.max(ctrl.last_risks)))
            current = {(i, j): (scores[i], -i) > (scores[j], -j)
                       for i, nbr in env.graph_snapshot.items() for j in nbr if i < j
                       and i in env.graph_snapshot[j]}
            totals["pair_changes"] += sum(value != previous[k] for k, value in current.items() if k in previous)
            totals["pair_repeats"] += sum(k in previous for k in current)
            previous = current
            opportunities.extend(env.sample_opportunities)
        env.step(action)
        for event in getattr(ctrl, "recovery_events", []):
            event = event.copy()
            i = event["agent"]
            active = env.evaluated_mask.copy()
            active[i] = False
            others = np.flatnonzero(active)
            gaps = np.linalg.norm(env.pos[others]-env.pos[i],axis=1) - env.specs[i].typ.radius - np.array([env.specs[j].typ.radius for j in others])
            event["next_clearance"] = float(gaps.min()) if len(gaps) and env.evaluated_mask[i] else None
            event["next_flag"] = bool(env.evaluated_mask[i] and np.any(gaps <= Config.COLLISION_BUFFER))
            recovery_events.append(event)
        for event in env.admission_events:
            if event["next_step_clearance"] is None and env.t > event["admission_step"]:
                i=event["agent"]; others=np.flatnonzero(env.evaluated_mask)
                others=others[others!=i]
                gaps=np.linalg.norm(env.pos[others]-env.pos[i],axis=1)-env.specs[i].typ.radius-np.array([env.specs[j].typ.radius for j in others])
                event["next_step_clearance"]=float(gaps.min()) if len(gaps) else None
    row = episode_metrics(env, durations)
    row["completion_time"] = (row["completion_time"] if row["success_rate"] else steps * Config.DT)
    row.update(totals)
    row.update(seed=seed, method=method, scenario=scenario, count=count, steps=steps,
               device=device_name(), backend="cuda", admitted=int(env.admitted.sum()))
    row["wall_ms"] = (1000 * np.asarray(durations)).tolist()
    row["max_degree"] = degrees
    row["role_flips"] = totals["pair_changes"] / max(totals["pair_repeats"], 1)
    row["fallback_rate"] = totals["fallbacks"] / max(totals["plans"], 1)
    row["arrival_times"] = np.where(env.done & (~env.collided), env.finish_step * Config.DT,
                                     steps * Config.DT).tolist()
    row["energy"] = float(Config.DT * np.square(command_log).sum() / count)
    row["travel_ratio"] = float(np.sum(env.travel) / np.sum(np.linalg.norm(env.goals() - np.array([s.start for s in env.specs]), axis=1)))
    for event in recovery_events:
        i=event["agent"]
        event["task_completed_without_flag"]=bool(env.done[i] and not env.collided[i])
        event["agent_flagged_by_end"]=bool(env.collided[i])
    row["recovery_events"]=recovery_events
    row["admission_events"]=env.admission_events
    row["minimum_clearance_by_agent"]=np.where(np.isfinite(env.min_pair_clearance),env.min_pair_clearance,1e6).tolist()
    # Audit selected directed edges at 1 and H steps against realized neighbors.
    audit = {str(h): {"n": 0, "errors": [], "bounds": [], "under": 0, "heuristic_under": 0}
             for h in (1, Config.HORIZON)}
    for time_index, i, j, age, padding in opportunities if audit_predictions else []:
        for h in (1, Config.HORIZON):
            final = time_index + h
            if final >= len(env.history) or not env.history[final]["active"][j]:
                continue
            obs = env.history[time_index - age]
            prediction = obs["pos"][j] + h * Config.DT * obs["vel"][j]
            err = float(np.linalg.norm(env.history[final]["pos"][j] - prediction))
            bound = float(cv_bound(env.specs[j].typ, age, h, env.noise_bound))
            stats = audit[str(h)]
            stats["n"] += 1
            stats["errors"].append(round(err, 5))
            stats["bounds"].append(round(bound, 5))
            stats["under"] += int(err > bound + 1e-8)
            stats["heuristic_under"] += int(err > padding)
    row["audit"] = audit
    traces = {
        "positions": [s["pos"].tolist() for s in env.history],
        "active": [s["active"].tolist() for s in env.history],
        "velocities": [s["vel"].tolist() for s in env.history],
        "commands": command_log,
        "finish_step": np.nan_to_num(env.finish_step, nan=steps).tolist(),
        "radii": [t.radius for t in env.types()],
        "types": [t.name for t in env.types()],
        "goals": env.goals().tolist(),
        "done": env.done.tolist(),
        "collided": env.collided.tolist(),
        "risk": risks,
    }
    return row, traces


def calibrate(method):
    folder = Path(__file__).parent / "results" / "cuda_development"
    folder.mkdir(exist_ok=True, parents=True)
    records = []
    for factor in FACTORS:
        for seed, scenario in DEVELOPMENT:
            count = 12
            row, _ = episode(count, seed, scenario, method, tuning=factor)
            row["factor"] = factor
            records.append(row)
            print(method, factor, seed, scenario, row["success_rate"], row["collision_rate"], flush=True)
    filename = re.sub(r"[^A-Za-z0-9_-]", "", method) + ".json"
    (folder / filename).write_text(json.dumps(records, default=lambda x: x.item(), allow_nan=False))


def freeze_calibration():
    folder = OUTPUT.parent / "cuda_development"
    choices = {}
    for method in CALIBRATED_METHODS:
        filename = re.sub(r"[^A-Za-z0-9_-]", "", method) + ".json"
        rows = json.loads((folder / filename).read_text(encoding="utf-8"))
        for factor in FACTORS:
            selected = [r for r in rows if r["factor"] == factor]
            if {(r["seed"], r["scenario"]) for r in selected} != set(DEVELOPMENT) or any(
                    r["backend"] != "cuda" or r["method"] != method for r in selected):
                raise ValueError(f"Incomplete CUDA development records for {method}")
        def score(factor):
            selected = [r for r in rows if r["factor"] == factor]
            return tuple(sum(r[key] for r in selected) * sign for key, sign in
                         (("collision_rate", 1), ("success_rate", -1), ("energy", 1)))

        choices[method] = min(FACTORS, key=score)
    CALIBRATION.write_text(json.dumps(choices, indent=2) + "\n", encoding="utf-8")


def interval(values):
    a = np.array(values, dtype=float)
    mean = float(a.mean())
    half = float(student_t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0
    return mean, mean - half, mean + half


def run(groups, seeds, refresh=False):
    OUTPUT.mkdir(exist_ok=True, parents=True)
    cache = {}
    for group in groups:
        target = OUTPUT / f"{group}.json"
        if target.exists():
            previous = json.loads(target.read_text(encoding="utf-8"))
            for item in previous:
                r = item["record"]
                r["method"] = canonical_method(r["method"])
                if r.get("backend") == "cuda":
                    cache[(r["count"], r["seed"], r["scenario"], r["method"])] = (r, item.get("trace"))
        result = []
        for count, scenario, method in tasks(group):
            if refresh and not needs_direction_confirmation(scenario, method):
                continue
            for seed in seeds:
                key = (count, seed, scenario, method)
                if key not in cache:
                    cache[key] = episode(count, seed, scenario, method)
            for seed in seeds:
                record, trace = cache[(count, seed, scenario, method)]
                payload = {"record": record}
                if trace is not None and seed == seeds[0] and group in ("main", "open", "scale", "ablation"):
                    payload["trace"] = trace
                result.append(payload)
            print(group, count, scenario, method, f"{100 * np.mean([r['record']['success_rate'] for r in result[-len(seeds):]]):.1f}%", flush=True)
            temporary = OUTPUT / f"{group}.json.tmp"
            temporary.write_text(json.dumps(result, allow_nan=False, default=lambda x: x.item()), encoding="utf-8")
            temporary.replace(OUTPUT / f"{group}.json")


def needs_direction_confirmation(scenario, method):
    return scenario in ("open", "weak brakes", "delay", "combined") and method not in RECENT_METHODS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("full", "fast", "exp1", "exp2", "exp5", "tune", "freeze",
                                          "latency", "latency_density", *GROUPS, *COVERAGE_GROUPS))
    parser.add_argument("--method", choices=RECENT_METHODS)
    parser.add_argument("--smoke", action="store_true", help="Run one seed and write to results/cuda_smoke")
    parser.add_argument("--refresh-direction", action="store_true",
                        help="Reevaluate delayed-packet and reduced-braking configurations")
    args = parser.parse_args()
    if args.group == "freeze":
        freeze_calibration()
        return
    if args.group == "tune":
        if args.method is None:
            parser.error("tune requires --method")
        calibrate(args.method)
        return
    aliases = {"fast": "main", "exp1": "main", "exp2": "scale", "exp5": "gains"}
    groups = (*GROUPS, *COVERAGE_GROUPS) if args.group == "full" else (aliases.get(args.group, args.group),)
    global OUTPUT
    if args.smoke or args.group == "fast":
        OUTPUT = OUTPUT.parent / "cuda_smoke"
    elif args.refresh_direction:
        OUTPUT = OUTPUT.parent / "cuda_direction_confirmation"
    seeds = SEEDS[:1] if args.smoke or args.group == "fast" else SEEDS
    run(groups, seeds, refresh=args.refresh_direction)


if __name__ == "__main__":
    main()

