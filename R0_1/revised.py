"""Vectorized, finite-candidate implementation for the revised study."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import Config
from cuda_planning import hero_candidates
from controllers import BaseController, _unit


ROLE_WEIGHTS = np.array([0.30, 0.28, 0.18, 0.16, -0.12])
# Common bounds for all nodes, including nodes that join after initialization.
ROLE_SPAN = 0.12 + 0.30 + 0.28 + 0.18 + 0.16
BRAKING_OFFSET = 0.8
GEOMETRY_BUFFER = Config.COLLISION_BUFFER
CONTINUATION_TIME = 0.5  # Seconds multiplying the previous acceleration command.


@dataclass(frozen=True)
class Design:
    role: str = "dynamic"
    omit: int | None = None
    adaptive: bool = True
    gate: bool = True
    base_margin: float = Config.BASE_MARGIN
    risk_weight: float = 12.0
    brake_gain: float = Config.TUBE_BRAKE_GAIN
    age_gain: float = Config.TUBE_LATENCY_GAIN
    density_gain: float = Config.TUBE_DENSITY_GAIN
    preview: float = 4.0
    detour_gain: float = 1.0
    continuation: bool = True
    age_discount: float = 4.0
    waiting_release: bool = True  # Optional warehouse-only risk-weight adaptation.
    rack_weight: float = 250.0
    lane_weight: float = 85.0


def norm(values):
    return np.linalg.norm(values, axis=-1)


def project_speed(velocity, max_speed):
    return velocity * np.minimum(1.0, max_speed / np.maximum(norm(velocity), 1e-12))[..., None]


def role_scores(env, graph, design):
    if design.role == "none":
        return np.zeros(env.n_agents)
    types = env.types()
    if design.role == "class":
        return np.clip([typ.priority_bias for typ in types], 0, 1)
    features = np.column_stack((
        1 - np.clip([typ.max_decel / 3.2 for typ in types], 0, 1),
        1 / (1 + norm(env.goals() - env.pos) / 18),
        np.clip(norm(env.vel) / [typ.max_speed for typ in types], 0, 1),
        np.clip([typ.priority_bias for typ in types], 0, 1),
        np.clip([len(graph[i]) / 6 for i in range(env.n_agents)], 0, 1),
    ))
    weights = ROLE_WEIGHTS.copy()
    if design.omit is not None:
        weights[design.omit] = 0
    return (features @ weights + 0.12) / ROLE_SPAN


def cv_bound(typ, age_steps, steps, accel_noise=0.0):
    """Neighbor position error relative to an unextrapolated stale CV packet."""
    ts = np.asarray(steps) * Config.DT
    age = np.asarray(age_steps) * Config.DT
    acceleration = typ.max_accel + accel_noise
    return (typ.max_speed * age + ts * acceleration * age
            + acceleration * ts * (ts + Config.DT) / 2)


class SampledMPC(BaseController):
    def __init__(self, design=Design()):
        self.design = design
        self.angles = np.linspace(-1.35, 1.35, 13)

    def act(self, env):
        graph = env.graph()
        scores = role_scores(env, graph, self.design)
        # Simulation transport publishes an immutable (epoch, score) message.
        self.score_messages = {i:(int(env.t),float(s)) for i,s in enumerate(scores)}
        self.last_roles = scores
        self.last_margins = np.zeros(env.n_agents)
        self.last_risks = np.zeros(env.n_agents)
        self.fallbacks = 0
        self.plans = 0
        self.recovery_events = []
        actions = np.zeros_like(env.pos)
        goals, types = env.goals(), env.types()
        for i in np.flatnonzero(env.active_mask()):
            actions[i] = self._plan(env, i, goals[i], types, graph[i], scores)
            self.plans += 1
        return actions

    def reset(self, env):
        super().reset(env)
        self.last_control = np.zeros_like(env.pos)

    def _plan(self, env, i, goal, types, neighbors, scores):
        typ = types[i]
        direct = _unit(goal - env.pos[i])
        towards = direct.copy()
        can_preview = hasattr(env, "wall_boxes") or typ.max_speed <= 10 * Config.DT * typ.max_decel
        if neighbors and self.design.role != "none" and self.design.detour_gain and can_preview:
            other_p, other_v, preview_ages = map(np.asarray, zip(*(env.observe(j) for j in neighbors)))
            to_other_goals = env.goals()[neighbors] - other_p
            other_intent = to_other_goals / np.maximum(norm(to_other_goals), 1e-9)[:, None]
            other_intent *= np.array([types[j].max_speed for j in neighbors])[:, None]
            other_intent[np.asarray(env.done)[neighbors]] = 0
            relative = env.pos[i] - other_p
            relative_v = typ.max_speed * direct - .5 * (other_intent + other_v)
            approach_t = np.clip(-np.sum(relative * relative_v, axis=1)
                                 / np.maximum(norm(relative_v)**2, 1e-9), 0, self.design.preview)
            closest = norm(relative + approach_t[:, None] * relative_v)
            clearance = typ.radius + np.array([types[j].radius for j in neighbors]) + 1.0
            activation = np.maximum(0, 1 - closest / clearance)
            activation *= np.clip(1 - approach_t / self.design.preview, 0, 1)
            if self.design.age_discount:
                latency_motion = preview_ages * Config.DT * np.array([types[j].max_speed for j in neighbors])
                activation *= np.exp(-self.design.age_discount * latency_motion / clearance)
            yield_share = .7 + np.maximum(scores[neighbors] - scores[i], 0)
            bypass = self.design.detour_gain * np.sum(activation * yield_share)
            bypass = min(bypass, 1.8)
            lateral_direction = np.array([direct[1], -direct[0]])
            if hasattr(env, "bypass_direction"):
                lateral_direction = env.bypass_direction(i, direct, lateral_direction)
            towards = _unit(direct + bypass * lateral_direction)
        side = np.array([-towards[1], towards[0]])
        headings = np.cos(self.angles)[:, None] * towards + np.sin(self.angles)[:, None] * side
        speeds = np.array([0.0, .4, .7, 1.0]) * typ.max_speed
        targets = (headings[:, None] * speeds[None, :, None]).reshape(-1, 2)
        targets = np.vstack((targets, env.vel[i] + CONTINUATION_TIME * self.last_control[i]))
        observations = [env.observe(j) for j in neighbors]
        if observations:
            obs_p, obs_v, ages = map(np.asarray, zip(*observations))
        else:
            obs_p, obs_v, ages = np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
        other_types = [types[j] for j in neighbors]
        geometry = typ.radius + np.array([t.radius for t in other_types])
        uncertainty = np.array([cv_bound(t, age, 1, env.noise_bound)
                                for t, age in zip(other_types, ages)])
        uncertainty += env.noise_bound * Config.DT**2
        if self.design.adaptive:
            braking = np.maximum(0, np.array([t.max_speed / t.max_decel for t in other_types])
                                 - BRAKING_OFFSET)
            latency = np.maximum(ages * Config.DT, [t.latency for t in other_types])
            padding = (self.design.base_margin + self.design.brake_gain * braking
                       + self.design.age_gain * (typ.latency + latency)
                       + self.design.density_gain * min(len(neighbors), Config.TUBE_DENSITY_CAP))
        else:
            padding = np.full(len(neighbors), Config.FIXED_MARGIN)
        margin = geometry + padding
        if hasattr(env, 'sample_opportunities'):
            env.sample_opportunities.extend((env.t, i, j, int(age), float(pad))
                                            for j, age, pad in zip(neighbors, ages, padding))
        self.last_margins[i] = float(np.max(margin)) if neighbors else 0.0
        gaps = scores[neighbors] - scores[i]
        ties = (gaps == 0) & (np.asarray(neighbors) < i)
        yielding = np.maximum(gaps, 0) + 0.05 * ties if self.design.role != "none" else np.zeros(len(neighbors))
        matched = np.array([self.score_messages[j][0] == self.score_messages[i][0] == env.t
                            for j in neighbors],dtype=bool)
        yielding = np.where(matched,yielding,0.0)
        result = hero_candidates(env, i, goal, typ, targets, obs_p, obs_v, margin, geometry,
                                 geometry + GEOMETRY_BUFFER + uncertainty, yielding,
                                 self.design.continuation, self.design.risk_weight,
                                 waiting_release=self.design.waiting_release,
                                 rack_weight=self.design.rack_weight,
                                 lane_weight=self.design.lane_weight)
        cost, risk, first, preview, recovery = result[:, :5].T
        feasible = (first > 0) & (preview > 0)
        if feasible.any() and self.design.gate:
            selected = np.argmin(np.where(feasible, cost, np.inf))
        elif self.design.gate:
            self.fallbacks += 1
            recovery = recovery - .0001 * cost
            if (first > 0).any():
                recovery = np.where(first > 0, recovery, -np.inf)
            selected = np.argmax(recovery)
            self.recovery_events.append({"step":env.t,"agent":int(i),
                                         "screened":bool(first[selected] > 0)})
        else:
            selected = np.argmin(cost)
        self.last_risks[i] = float(risk[selected])
        control = result[selected, 5:7].astype(float)
        self.last_control[i] = control
        return control
