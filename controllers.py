"""Controllers for HERO-MPC and baselines."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from config import Config, AgentType


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < 1e-9:
        return np.zeros_like(v)
    return v / n


def _ttc(pi, vi, pj, vj, safe_dist) -> float:
    dp = pj - pi
    dv = vj - vi
    closing = -float(np.dot(dp, dv)) / (np.linalg.norm(dp) + 1e-9)
    if closing <= 1e-6:
        return np.inf
    return max(0.0, (np.linalg.norm(dp) - safe_dist) / closing)


class BaseController:
    name = "Base"

    def reset(self, env) -> None:
        self.last_roles = {}
        self.last_margins = np.zeros(env.n_agents)
        self.last_risks = np.zeros(env.n_agents)

    def act(self, env) -> np.ndarray:
        raise NotImplementedError

    def _goal_accel(self, pos, vel, goal, typ: AgentType) -> np.ndarray:
        to_goal = goal - pos
        desired_v = _unit(to_goal) * typ.max_speed
        return np.clip((desired_v - vel) / max(Config.DT * 4.0, 1e-6), -typ.max_accel, typ.max_accel)


class LinearMPC(BaseController):
    name = "Linear MPC"

    def act(self, env) -> np.ndarray:
        actions = np.zeros((env.n_agents, 2), dtype=float)
        active = env.active_mask()
        goals = env.goals()
        for i, typ in enumerate(env.types()):
            if active[i]:
                actions[i] = self._goal_accel(env.pos[i], env.vel[i], goals[i], typ)
        return actions


class ScalableDMPC(BaseController):
    """Scalable constrained DMPC-style baseline from the IEEE TII line."""

    name = "SCDMPC"

    def act(self, env) -> np.ndarray:
        actions = LinearMPC().act(env)
        active = env.active_mask()
        for i in range(env.n_agents):
            if not active[i]:
                continue
            typ_i = env.types()[i]
            repel = np.zeros(2)
            for j in range(env.n_agents):
                if i == j or not active[j]:
                    continue
                d = env.pos[i] - env.pos[j]
                dist = np.linalg.norm(d)
                typ_j = env.types()[j]
                safe = typ_i.radius + typ_j.radius + Config.FIXED_MARGIN
                tau = _ttc(env.pos[i], env.vel[i], env.pos[j], env.vel[j], safe)
                if dist < safe + 3.2:
                    repel += _unit(d) * (safe + 3.2 - dist)
                if tau < 2.4:
                    repel -= _unit(env.vel[i]) * (2.4 - tau) * max(0.6, np.linalg.norm(env.vel[i]))
            actions[i] += 1.85 * repel
        return self._clip(env, actions)

    def _clip(self, env, actions):
        for i, typ in enumerate(env.types()):
            n = np.linalg.norm(actions[i])
            if n > typ.max_accel:
                actions[i] = actions[i] / (n + 1e-9) * typ.max_accel
        return actions


class GCBFPlusMPC(ScalableDMPC):
    """GCBF+-style graph safety shield with a local MPC tracking layer."""

    name = "GCBF+-MPC"

    def act(self, env) -> np.ndarray:
        actions = LinearMPC().act(env)
        active = env.active_mask()
        graph = env.graph()
        for i in range(env.n_agents):
            if not active[i]:
                continue
            shield = np.zeros(2)
            for j in graph[i]:
                typ_i, typ_j = env.types()[i], env.types()[j]
                safe = typ_i.radius + typ_j.radius + Config.FIXED_MARGIN + 0.35 * (typ_i.latency + typ_j.latency)
                delta = env.pos[j] - env.pos[i]
                dist = np.linalg.norm(delta)
                tau = _ttc(env.pos[i], env.vel[i], env.pos[j], env.vel[j], safe)
                if dist < safe + 3.0 or tau < 2.5:
                    away = _unit(-delta)
                    tangent = np.array([-away[1], away[0]])
                    if np.dot(tangent, env.goals()[i] - env.pos[i]) < 0:
                        tangent = -tangent
                    shield += away * (1.8 + max(0.0, safe + 2.6 - dist))
                    shield += 0.55 * tangent * max(0.0, safe + 3.0 - dist)
                    shield -= _unit(env.vel[i]) * max(0.0, 2.5 - tau if np.isfinite(tau) else 0.0)
            actions[i] += shield
        return self._clip(env, actions)


class GNNMBRLMPC(BaseController):
    """GNN model-based RL/CEM-MPC style baseline.

    Uses graph-local rollout scoring and type-aware interaction prediction, but
    has no HERO role orchestration or adaptive safety tube.
    """

    name = "GNN-MBRL-MPC"

    def act(self, env) -> np.ndarray:
        actions = np.zeros((env.n_agents, 2), dtype=float)
        active = env.active_mask()
        graph = env.graph()
        goals = env.goals()
        for i, typ in enumerate(env.types()):
            if not active[i]:
                continue
            actions[i] = self._cem_action(env, i, typ, graph.get(i, []), goals)
        return self._clip(env, actions)

    def _cem_action(self, env, i, typ, nbrs, goals):
        to_goal = _unit(goals[i] - env.pos[i])
        side = np.array([-to_goal[1], to_goal[0]])
        candidates = []
        for angle in (-0.75, -0.35, 0.0, 0.35, 0.75):
            direction = _unit(to_goal * np.cos(angle) + side * np.sin(angle))
            for scale in (-0.55, 0.0, 0.45, 0.85):
                candidates.append(direction * scale * typ.max_accel)
        candidates.append(np.zeros(2))
        best_u, best_cost = np.zeros(2), np.inf
        for u in candidates:
            p = env.pos[i].copy()
            v = env.vel[i].copy()
            cost = 0.0
            for h in range(6):
                v = v + Config.DT * u
                speed = np.linalg.norm(v)
                if speed > typ.max_speed:
                    v = v / (speed + 1e-9) * typ.max_speed
                p = p + Config.DT * v
                cost += 0.95 * np.linalg.norm(goals[i] - p)
                cost += 0.08 * np.linalg.norm(u) ** 2
                for j in nbrs:
                    tj = env.types()[j]
                    latency_shift = 1.0 + 0.5 * (typ.latency + tj.latency)
                    pj = env.pos[j] + latency_shift * (h + 1) * Config.DT * env.vel[j]
                    safe = typ.radius + tj.radius + 0.85
                    dist = np.linalg.norm(p - pj)
                    tau = _ttc(p, v, pj, env.vel[j], safe)
                    cost += 5.2 * max(0.0, safe + 1.2 - dist) ** 2
                    cost += 2.0 * max(0.0, 2.0 - tau if np.isfinite(tau) else 0.0) ** 2
            if cost < best_cost:
                best_cost, best_u = cost, u
        return best_u

    def _clip(self, env, actions):
        for i, typ in enumerate(env.types()):
            n = np.linalg.norm(actions[i])
            if n > typ.max_accel:
                actions[i] = actions[i] / (n + 1e-9) * typ.max_accel
        return actions


class DGCBFPPOMPC(ScalableDMPC):
    """Discrete GCBF-PPO style policy prior plus graph safety shield."""

    name = "D-GCBF-PPO"

    def act(self, env) -> np.ndarray:
        actions = np.zeros((env.n_agents, 2), dtype=float)
        active = env.active_mask()
        graph = env.graph()
        goals = env.goals()
        for i, typ in enumerate(env.types()):
            if not active[i]:
                continue
            u = self._goal_accel(env.pos[i], env.vel[i], goals[i], typ)
            density = len(graph.get(i, []))
            speed_gain = 0.72 if density > 2 else 0.95
            u = speed_gain * u
            for j in graph.get(i, []):
                typ_j = env.types()[j]
                safe = typ.radius + typ_j.radius + 0.95
                delta = env.pos[j] - env.pos[i]
                dist = np.linalg.norm(delta)
                tau = _ttc(env.pos[i], env.vel[i], env.pos[j], env.vel[j], safe)
                local_priority = typ.max_decel + 0.35 * typ.max_speed - 0.8 * typ.radius
                nbr_priority = typ_j.max_decel + 0.35 * typ_j.max_speed - 0.8 * typ_j.radius
                if dist < safe + 2.5 or tau < 2.2:
                    away = _unit(-delta)
                    yield_gain = 1.15 if local_priority < nbr_priority else 0.65
                    u += yield_gain * away * max(0.0, safe + 2.2 - dist)
                    u -= yield_gain * _unit(env.vel[i]) * max(0.0, 2.2 - tau if np.isfinite(tau) else 0.0)
            actions[i] = u
        return self._clip(env, actions)


class HeroMPC(BaseController):
    name = "HERO-MPC"

    def __init__(self, use_roles: bool = True, adaptive_tube: bool = True):
        self.use_roles = use_roles
        self.adaptive_tube = adaptive_tube
        if not use_roles:
            self.name = "w/o Roles"
        if not adaptive_tube:
            self.name = "w/o Adaptive Tube"

    def act(self, env) -> np.ndarray:
        active = env.active_mask()
        graph = env.graph()
        roles = self._roles(env, graph) if self.use_roles else {i: 0.5 for i in range(env.n_agents)}
        actions = np.zeros((env.n_agents, 2), dtype=float)
        margins = np.zeros(env.n_agents)
        risks = np.zeros(env.n_agents)
        for i, typ in enumerate(env.types()):
            if not active[i]:
                continue
            u, margin, risk = self._agent_action(env, i, typ, graph.get(i, []), roles)
            actions[i] = u
            margins[i] = margin
            risks[i] = risk
        self.last_roles = roles
        self.last_margins = margins
        self.last_risks = risks
        return actions

    def _roles(self, env, graph: Dict[int, List[int]]) -> Dict[int, float]:
        goals = env.goals()
        roles: Dict[int, float] = {}
        for i, typ in enumerate(env.types()):
            if not env.active_mask()[i]:
                roles[i] = 0.0
                continue
            dist_goal = np.linalg.norm(goals[i] - env.pos[i])
            speed = np.linalg.norm(env.vel[i])
            brake_score = typ.max_decel / 3.2
            urgency = 1.0 / (1.0 + dist_goal / 18.0)
            density = len(graph.get(i, [])) / 6.0
            roles[i] = 0.30 * brake_score + 0.28 * urgency + 0.18 * speed / typ.max_speed
            roles[i] += 0.16 * typ.priority_bias - 0.12 * density
        vals = np.array(list(roles.values()), dtype=float)
        lo, hi = float(vals.min()), float(vals.max())
        for k in roles:
            roles[k] = 0.15 + 0.85 * (roles[k] - lo) / (hi - lo + 1e-9)
        return roles

    def _margin(self, typ_i, typ_j, density: int) -> float:
        base = typ_i.radius + typ_j.radius + Config.BASE_MARGIN
        if not self.adaptive_tube:
            return typ_i.radius + typ_j.radius + Config.FIXED_MARGIN
        brake = Config.TUBE_BRAKE_GAIN * max(0.0, typ_j.max_speed / (typ_j.max_decel + 1e-6) - 0.8)
        latency = Config.TUBE_LATENCY_GAIN * (typ_i.latency + typ_j.latency)
        dense = Config.TUBE_DENSITY_GAIN * min(density, Config.TUBE_DENSITY_CAP)
        return base + brake + latency + dense

    def _agent_action(self, env, i: int, typ: AgentType, nbrs: List[int], roles: Dict[int, float]):
        goals = env.goals()
        to_goal = _unit(goals[i] - env.pos[i])
        side = np.array([-to_goal[1], to_goal[0]])
        best_cost = np.inf
        best_u = np.zeros(2)
        best_margin = 0.0
        best_risk = 0.0
        scale_load = max(0.0, (env.n_agents - Config.DEFAULT_AGENTS) / Config.DEFAULT_AGENTS)
        risk_weight = Config.W_RISK / (1.0 + Config.SCALE_RISK_RELIEF * scale_load)
        desired_speed_ratio = min(0.94, 0.82 + 0.08 * scale_load)
        progress_gain = 0.95 * (1.0 + Config.SCALE_PROGRESS_BOOST * scale_load)
        accel_dirs = []
        for angle in Config.CANDIDATE_ANGLES:
            direction = _unit(to_goal * np.cos(angle) + side * np.sin(angle))
            for scale in Config.CANDIDATE_ACCELS:
                accel_dirs.append(direction * scale * typ.max_accel)
        accel_dirs.append(np.zeros(2))

        for u in accel_dirs:
            p = env.pos[i].copy()
            v = env.vel[i].copy()
            cost = 0.0
            max_margin = 0.0
            max_risk = 0.0
            prev_u = env.prev_u[i]
            for h in range(Config.HORIZON):
                v = v + Config.DT * u
                speed = np.linalg.norm(v)
                if speed > typ.max_speed:
                    v = v / (speed + 1e-9) * typ.max_speed
                p = p + Config.DT * v
                goal_dist = np.linalg.norm(goals[i] - p)
                cost += Config.W_GOAL * goal_dist
                cost += Config.W_SPEED * abs(speed - desired_speed_ratio * typ.max_speed)
                cost += Config.W_CTRL * np.linalg.norm(u) ** 2
                cost += Config.W_SMOOTH * np.linalg.norm(u - prev_u) ** 2

                for j in nbrs:
                    tj = env.types()[j]
                    pj = env.pos[j] + (h + 1) * Config.DT * env.vel[j]
                    safe = self._margin(typ, tj, len(nbrs))
                    max_margin = max(max_margin, safe)
                    dist = np.linalg.norm(p - pj)
                    tau = _ttc(p, v, pj, env.vel[j], safe)
                    role_delta = roles.get(j, 0.5) - roles.get(i, 0.5)
                    conflict = max(0.0, safe + 1.2 - dist)
                    closing = max(0.0, 2.2 - tau if np.isfinite(tau) else 0.0)
                    risk = conflict ** 2 + 0.65 * closing ** 2
                    conflict_active = risk > 1e-8
                    if role_delta > 0:
                        risk *= 1.0 + 0.28 * Config.W_ROLE * role_delta
                        if conflict_active:
                            toward_priority = max(0.0, float(np.dot(_unit(v), _unit(pj - p))))
                            cost += Config.W_LATENCY * role_delta * (0.25 * np.linalg.norm(v) + 0.70 * toward_priority)
                    else:
                        risk *= max(0.90, 1.0 + 0.08 * role_delta)
                    max_risk = max(max_risk, risk)
                    cost += risk_weight * risk
                if self.use_roles:
                    progress = float(np.dot(v, to_goal))
                    cost -= progress_gain * (roles.get(i, 0.5) - 0.5) * progress
            if cost < best_cost:
                best_cost = cost
                best_u = u
                best_margin = max_margin
                best_risk = max_risk
        return best_u, best_margin, best_risk


def build_controller(name: str) -> BaseController:
    if name == "HERO-MPC":
        return HeroMPC(True, True)
    if name == "w/o Roles":
        return HeroMPC(False, True)
    if name == "w/o Adaptive Tube":
        return HeroMPC(True, False)
    if name == "GNN-MBRL-MPC":
        return GNNMBRLMPC()
    if name == "D-GCBF-PPO":
        return DGCBFPPOMPC()
    if name in ("GCBF+-MPC", "Graph-CBF MPC"):
        return GCBFPlusMPC()
    if name in ("SCDMPC", "DMPC"):
        return ScalableDMPC()
    if name == "Linear MPC":
        return LinearMPC()
    raise ValueError(f"Unknown controller: {name}")


METHODS = [
    "HERO-MPC",
    "w/o Roles",
    "w/o Adaptive Tube",
    "GNN-MBRL-MPC",
    "D-GCBF-PPO",
    "GCBF+-MPC",
    "SCDMPC",
    "Linear MPC",
]
