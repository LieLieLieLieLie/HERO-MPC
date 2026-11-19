"""Deterministic tracking and repulsion references for the revised study."""

from __future__ import annotations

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


class NominalTracking(BaseController):
    name = "Nominal tracking"

    def act(self, env) -> np.ndarray:
        actions = np.zeros((env.n_agents, 2), dtype=float)
        active = env.active_mask()
        goals = env.goals()
        for i, typ in enumerate(env.types()):
            if active[i]:
                actions[i] = self._goal_accel(env.pos[i], env.vel[i], goals[i], typ)
        return actions


class RepulsionDMPC(BaseController):
    """Nominal tracking plus distance repulsion and closing-time braking."""

    name = "Repulsion DMPC"

    def act(self, env) -> np.ndarray:
        actions = NominalTracking().act(env)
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
