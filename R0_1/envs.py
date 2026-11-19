"""Heterogeneous multi-agent simulation environment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from config import Config, AgentType


@dataclass
class AgentSpec:
    agent_id: int
    type_key: str
    typ: AgentType
    start: np.ndarray
    goal: np.ndarray
    active_from: int = 0
    active_until: Optional[int] = None


class HeterogeneousFleetEnv:
    """Warehouse-style crossing task with heterogeneous open-team agents."""

    def __init__(self, n_agents: int = Config.DEFAULT_AGENTS, seed: int = 0,
                 open_team: bool = False, task_scale: float = 1.0):
        self.n_agents = n_agents
        self.seed = seed
        self.open_team = open_team
        self.task_scale = task_scale
        self.rng = np.random.default_rng(seed)
        self.specs = self._make_specs()
        self.reset()

    def _make_specs(self) -> List[AgentSpec]:
        type_keys = Config.OPEN_TEAM_TYPES if self.open_team else Config.TRAIN_TYPES
        radius = 22.0 * self.task_scale
        specs: List[AgentSpec] = []
        for i in range(self.n_agents):
            theta = 2.0 * np.pi * i / self.n_agents
            jitter = self.rng.normal(0.0, 0.45, size=2)
            start = np.array([radius * np.cos(theta), radius * np.sin(theta)], dtype=float) + jitter
            goal_theta = theta + np.pi + self.rng.normal(0.0, 0.08)
            goal = np.array([radius * np.cos(goal_theta), radius * np.sin(goal_theta)], dtype=float)
            key = type_keys[i % len(type_keys)]
            active_from = 0
            active_until = None
            if self.open_team and i >= max(6, self.n_agents - 4):
                active_from = Config.JOIN_STEP + 4 * (i % 4)
            if self.open_team and i in (2, 5):
                active_until = Config.DROP_STEP + 5 * (i % 2)
            specs.append(AgentSpec(i, key, Config.TYPES[key], start, goal, active_from, active_until))
        self.rng.shuffle(specs)
        for i, spec in enumerate(specs):
            spec.agent_id = i
        return specs

    def reset(self) -> np.ndarray:
        self.t = 0
        self.pos = np.vstack([s.start for s in self.specs]).astype(float)
        self.vel = np.zeros((self.n_agents, 2), dtype=float)
        self.prev_u = np.zeros((self.n_agents, 2), dtype=float)
        self.done = np.zeros(self.n_agents, dtype=bool)
        self.collided = np.zeros(self.n_agents, dtype=bool)
        self.min_pair_clearance = np.full(self.n_agents, np.inf, dtype=float)
        self.travel = np.zeros(self.n_agents, dtype=float)
        self.finish_step = np.full(self.n_agents, np.nan, dtype=float)
        self.history = []
        self._record()
        return self.state()

    def state(self) -> np.ndarray:
        return np.hstack([self.pos, self.vel])

    def goals(self) -> np.ndarray:
        return np.vstack([s.goal for s in self.specs])

    def type_keys(self) -> List[str]:
        return [s.type_key for s in self.specs]

    def types(self) -> List[AgentType]:
        return [s.typ for s in self.specs]

    def active_mask(self) -> np.ndarray:
        mask = np.ones(self.n_agents, dtype=bool)
        for i, spec in enumerate(self.specs):
            if self.t < spec.active_from:
                mask[i] = False
            if spec.active_until is not None and self.t >= spec.active_until:
                mask[i] = False
        return mask & (~self.done)

    def graph(self) -> Dict[int, List[int]]:
        active = self.active_mask()
        graph: Dict[int, List[int]] = {i: [] for i in range(self.n_agents)}
        for i in range(self.n_agents):
            if not active[i]:
                continue
            ri = self.specs[i].typ.sense_radius
            for j in range(self.n_agents):
                if i == j or not active[j]:
                    continue
                if np.linalg.norm(self.pos[j] - self.pos[i]) <= ri:
                    graph[i].append(j)
        return graph

    def step(self, actions: np.ndarray) -> None:
        active = self.active_mask()
        old_pos = self.pos.copy()
        for i, spec in enumerate(self.specs):
            if not active[i]:
                continue
            typ = spec.typ
            u = np.asarray(actions[i], dtype=float)
            norm = np.linalg.norm(u)
            if norm > typ.max_accel:
                u = u / (norm + 1e-9) * typ.max_accel
            self.vel[i] += Config.DT * (u + self.disturbance(i))
            speed = np.linalg.norm(self.vel[i])
            if speed > typ.max_speed:
                self.vel[i] = self.vel[i] / (speed + 1e-9) * typ.max_speed
            self.pos[i] += Config.DT * self.vel[i]
            self.prev_u[i] = u
            self.travel[i] += np.linalg.norm(self.pos[i] - old_pos[i])

        self._update_status()
        self.t += 1
        self._record()

    def disturbance(self, agent):
        return np.zeros(2)

    def _update_status(self) -> None:
        active = self.active_mask()
        goals = self.goals()
        for i in range(self.n_agents):
            if active[i] and np.linalg.norm(self.pos[i] - goals[i]) <= Config.GOAL_RADIUS:
                self.done[i] = True
                if np.isnan(self.finish_step[i]):
                    self.finish_step[i] = self.t + 1

        for i in range(self.n_agents):
            for j in range(i + 1, self.n_agents):
                if not (active[i] and active[j]):
                    continue
                clearance = np.linalg.norm(self.pos[i] - self.pos[j]) - (
                    self.specs[i].typ.radius + self.specs[j].typ.radius
                )
                self.min_pair_clearance[i] = min(self.min_pair_clearance[i], clearance)
                self.min_pair_clearance[j] = min(self.min_pair_clearance[j], clearance)
                if clearance <= Config.COLLISION_BUFFER:
                    self.collided[i] = True
                    self.collided[j] = True

    def _record(self) -> None:
        self.history.append({
            "t": self.t,
            "pos": self.pos.copy(),
            "vel": self.vel.copy(),
            "active": self.active_mask().copy() if hasattr(self, "done") else np.ones(self.n_agents, dtype=bool),
            "done": self.done.copy() if hasattr(self, "done") else np.zeros(self.n_agents, dtype=bool),
            "collided": self.collided.copy() if hasattr(self, "collided") else np.zeros(self.n_agents, dtype=bool),
        })

    def all_finished(self) -> bool:
        active_or_future = np.zeros(self.n_agents, dtype=bool)
        for i, spec in enumerate(self.specs):
            future = self.t < spec.active_from
            currently = self.active_mask()[i]
            active_or_future[i] = future or currently
        return not np.any(active_or_future)
