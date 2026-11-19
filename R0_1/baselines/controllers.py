"""Recent optimization controllers specialized to the shared fleet dynamics.

The accompanying registry identifies the source equations and the model-level
adaptation for each method. The baseline implementations have no HERO role
score, capability padding, or HERO candidate filter.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri

from config import Config
from cuda_planning import feasible_controls, path_costs, target_rollouts
from controllers import BaseController, _unit
from revised import norm, project_speed


METHODS = ("RVC-NMPC", "Multi-Prio", "GCBF+", "HO-MPC", "MGR", "VO-CBF",
           "RA-CVaR", "C2U-MPPI", "UA-MPPI")


def preferred_velocity(env, i):
    typ = env.types()[i]
    error = env.goals()[i] - env.pos[i]
    limit = min(typ.max_speed, np.sqrt(2 * min(typ.max_accel, typ.max_decel)
                                     * max(norm(error) - .4, 0)))
    return _unit(error) * limit


def observed(env, neighbors):
    packets = [env.observe(j) for j in neighbors]
    position, velocity, age = map(np.asarray, zip(*packets))
    # A first-order timestamp correction is used by the model-based adapters.
    position = position + age[:, None] * Config.DT * velocity
    return position, velocity, age * Config.DT


def control_polygon(velocity, typ):
    angles = np.arange(16) * (2 * np.pi / 16)
    normals = np.column_stack((np.cos(angles), np.sin(angles)))
    shrink = np.cos(np.pi / 16)
    matrix = np.vstack((normals, Config.DT * normals))
    limit = np.r_[np.full(16, typ.max_accel * shrink),
                  typ.max_speed * shrink - normals @ velocity]
    return matrix, limit


def quadratic_projection(reference, matrix, bound, hessian=None):
    """Solve a strictly convex two-variable QP by its boundary candidates."""
    if hessian is None:
        hessian = np.eye(2)
    inverse = np.linalg.inv(hessian)
    candidates = [reference]
    transformed = matrix @ inverse
    denominator = np.sum(transformed * matrix, axis=1)
    projections = reference - ((matrix @ reference - bound)
                              / np.maximum(denominator, 1e-12))[:, None] * transformed
    candidates.extend(projections)
    first, second = np.triu_indices(len(matrix), 1)
    a, b = matrix[first], matrix[second]
    determinants = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    valid = np.abs(determinants) > 1e-9
    a, b = a[valid], b[valid]
    left, right = bound[first[valid]], bound[second[valid]]
    intersection = np.column_stack((left * b[:, 1] - a[:, 1] * right,
                                    a[:, 0] * right - left * b[:, 0]))
    intersection /= determinants[valid, None]
    candidates.extend(intersection)
    candidates = np.asarray(candidates)
    feasible = feasible_controls(candidates, matrix, bound)
    if not feasible.any():
        return None
    difference = candidates - reference
    objectives = np.einsum("ki,ij,kj->k", difference, hessian, difference)
    return candidates[np.argmin(np.where(feasible, objectives, np.inf))]


def stopping_barriers(env, i, neighbors, positions, velocities, alpha):
    typ = env.types()[i]
    relative = positions - env.pos[i]
    relative_v = velocities - env.vel[i]
    distances = norm(relative)
    normal = relative / np.maximum(distances, 1e-9)[:, None]
    radial = np.sum(relative_v * normal, axis=1)
    negative = np.minimum(radial, 0)
    acceleration = np.array([typ.max_accel + env.types()[j].max_accel for j in neighbors])
    radii = typ.radius + np.array([env.types()[j].radius for j in neighbors]) + .1
    barrier = distances - radii - negative**2 / (2 * acceleration)
    transverse = (norm(relative_v)**2 - radial**2) / np.maximum(distances, 1e-9)
    derivative = radial - negative / acceleration * transverse
    matrix = -negative[:, None] / acceleration[:, None] * normal
    bound = .5 * (derivative + alpha * barrier)
    enabled = negative < -1e-6
    return matrix[enabled], bound[enabled]


def reciprocal_planes(position, velocity, other_p, other_v, radii, horizon=3.0):
    """ORCA boundary normals and offsets, using the cut-off disk and cone legs."""
    normals, limits = [], []
    for delta, other_velocity, radius in zip(other_p - position, other_v, radii):
        relative_v = velocity - other_velocity
        squared = float(delta @ delta)
        if squared > radius**2:
            w = relative_v - delta / horizon
            dot = float(w @ delta)
            if dot < 0 and dot**2 > radius**2 * float(w @ w):
                magnitude = max(norm(w), 1e-9)
                normal = w / magnitude
                correction = (radius / horizon - magnitude) * normal
            else:
                leg = np.sqrt(max(squared - radius**2, 0))
                cross = delta[0] * w[1] - delta[1] * w[0]
                if cross > 0:
                    tangent = np.array([delta[0] * leg - delta[1] * radius,
                                        delta[0] * radius + delta[1] * leg]) / squared
                else:
                    tangent = -np.array([delta[0] * leg + delta[1] * radius,
                                         -delta[0] * radius + delta[1] * leg]) / squared
                correction = float(relative_v @ tangent) * tangent - relative_v
                normal = np.array([-tangent[1], tangent[0]])
        else:
            w = relative_v - delta / Config.DT
            magnitude = max(norm(w), 1e-9)
            normal = w / magnitude
            correction = (radius / Config.DT - magnitude) * normal
        normals.append(normal)
        limits.append(float(normal @ (velocity + .5 * correction)))
    return np.asarray(normals), np.asarray(limits)


class RecentController(BaseController):
    def __init__(self, method, tuning=1.0):
        self.name = method
        self.tuning = tuning

    def reset(self, env):
        super().reset(env)
        self.centers = np.full((env.n_agents, 2), np.nan)
        self.roundabout_radius = np.zeros(env.n_agents)
        self.warm = np.zeros((env.n_agents, 16, 2))
        self.rng = np.random.default_rng(env.seed + 417)

    def act(self, env):
        self.fallbacks, self.plans = 0, 0
        graph = env.graph()
        self.last_roles = np.zeros(env.n_agents)
        self.last_risks = np.zeros(env.n_agents)
        if self.name == "Multi-Prio":
            return self.multiple_priorities(env, graph)
        actions = np.zeros_like(env.pos)
        for i in np.flatnonzero(env.active_mask()):
            self.plans += 1
            neighbors = graph[i]
            target = preferred_velocity(env, i)
            if not neighbors:
                actions[i] = project_speed((target - env.vel[i]) / .5, env.types()[i].max_accel)
                continue
            positions, velocities, ages = observed(env, neighbors)
            if self.name in ("U-MPPI", "C2U-MPPI", "UA-MPPI"):
                action = self.path_integral(env, i, neighbors, positions, velocities, ages)
            elif self.name == "RVC-NMPC":
                action = self.reciprocal_mpc(env, i, neighbors, positions, velocities)
            elif self.name == "RA-CVaR":
                action = self.risk_cvar(env, i, neighbors, positions, velocities, ages)
            elif self.name == "HO-MPC":
                action = self.hierarchical_mpc(env, i, neighbors, positions, velocities)
            else:
                if self.name == "MGR":
                    target = self.roundabout(env, i, neighbors, positions, velocities, target)
                action = self.barrier_qp(env, i, neighbors, positions, velocities, target)
            actions[i] = action
        return actions

    def barrier_qp(self, env, i, neighbors, positions, velocities, target):
        typ = env.types()[i]
        reference = project_speed((target - env.vel[i]) / .5, typ.max_accel)
        matrix, bound = control_polygon(env.vel[i], typ)
        barrier_a, barrier_b = stopping_barriers(env, i, neighbors, positions, velocities, self.tuning)
        matrix = np.vstack((matrix, barrier_a))
        bound = np.r_[bound, barrier_b]
        hessian = np.eye(2)
        if self.name == "VO-CBF":
            relative = positions - env.pos[i]
            relative_v = velocities - env.vel[i]
            distance = norm(relative)
            radii = typ.radius + np.array([env.types()[j].radius for j in neighbors]) + .1
            leg = np.sqrt(np.maximum(distance**2 - radii**2, .001))
            h = np.sum(relative * relative_v, axis=1) + norm(relative_v) * leg
            gradient_p = relative_v + norm(relative_v)[:, None] * relative / leg[:, None]
            gradient_v = relative + leg[:, None] * relative_v / np.maximum(norm(relative_v), 1e-8)[:, None]
            drift = np.sum(gradient_p * relative_v, axis=1) + self.tuning * h
            u = reference.copy()
            for _ in range(4):
                # Eliminating the VO slack produces this convex squared hinge.
                violated = gradient_v @ u > drift
                if not violated.any():
                    break
                weight = 5 / np.maximum(distance[violated] / np.maximum(norm(relative_v[violated]), .1), .2)
                a = gradient_v[violated]
                hessian = np.eye(2) + (a.T * weight) @ a
                linear = reference + a.T @ (weight * drift[violated])
                new = quadratic_projection(np.linalg.solve(hessian, linear), matrix, bound, hessian)
                if new is None:
                    break
                u = new
            reference = u
        result = quadratic_projection(reference, matrix, bound, hessian)
        if result is None:
            self.fallbacks += 1
            return project_speed(-env.vel[i] / Config.DT, typ.max_accel)
        return result

    def roundabout(self, env, i, neighbors, positions, velocities, target):
        relative = positions - env.pos[i]
        relative_v = velocities - env.vel[i]
        time = np.clip(-np.sum(relative * relative_v, axis=1)
                       / np.maximum(norm(relative_v)**2, 1e-9), 0, 3.0)
        closest = norm(relative + time[:, None] * relative_v)
        radii = env.types()[i].radius + np.array([env.types()[j].radius for j in neighbors]) + .3
        conflict = (closest < radii) & (time > 0)
        if np.isnan(self.centers[i]).any() and conflict.any():
            j = np.flatnonzero(conflict)[np.argmin(time[conflict])]
            center = .5 * (env.pos[i] + positions[j]) + .5 * time[j] * (env.vel[i] + velocities[j])
            for other in (i, neighbors[j]):
                if np.isnan(self.centers[other]).any():
                    self.centers[other] = center
                    self.roundabout_radius[other] = max(radii[j], 2.4)
        if np.isnan(self.centers[i]).any():
            return target
        radial = env.pos[i] - self.centers[i]
        outward = _unit(radial)
        tangent = np.array([-outward[1], outward[0]])
        if norm(radial) > self.roundabout_radius[i] and float(target @ outward) > .3:
            self.centers[i] = np.nan
            return target
        correction = -.5 * (norm(radial) - self.roundabout_radius[i]) * outward
        return _unit(tangent + correction) * env.types()[i].max_speed

    def candidate_targets(self, env, i):
        direct = _unit(env.goals()[i] - env.pos[i])
        side = np.array([-direct[1], direct[0]])
        angles = np.linspace(-1.5, 1.5, 17)
        headings = np.cos(angles)[:, None] * direct + np.sin(angles)[:, None] * side
        return (headings[:, None] * (np.array([0, .4, .7, 1.0]) * env.types()[i].max_speed)[None, :, None]).reshape(-1, 2)

    def reciprocal_mpc(self, env, i, neighbors, positions, velocities):
        typ = env.types()[i]
        radii = typ.radius + np.array([env.types()[j].radius for j in neighbors]) + .15
        normals, bounds = reciprocal_planes(env.pos[i], env.vel[i], positions, velocities, radii)
        controls, p, v = target_rollouts(env, i, self.candidate_targets(env, i))
        times = Config.DT * np.arange(1, p.shape[1] + 1)
        delta = positions - env.pos[i]
        rel_v = env.vel[i] - velocities
        validity = np.maximum(np.sum(delta * rel_v, axis=1) / np.maximum(norm(rel_v)**2, 1e-9), 0)
        slack = np.maximum(bounds - np.einsum("chd,jd->chj", v, normals), 0)
        slack *= (times[:, None] <= validity)[None]
        objective = norm(env.goals()[i] - p).sum(axis=1) + self.tuning * 100 * (slack**2).sum(axis=(1, 2))
        if hasattr(env, "obstacle_cost"):
            objective += env.obstacle_cost(p, typ.radius)
        return controls[objective.argmin()]

    def hierarchical_mpc(self, env, i, neighbors, positions, velocities):
        controls, p, v = target_rollouts(env, i, self.candidate_targets(env, i))
        times = Config.DT * np.arange(1, p.shape[1] + 1)
        prediction = positions + times[:, None, None] * velocities
        radius = env.types()[i].radius + np.array([env.types()[j].radius for j in neighbors]) + .2
        gap = norm(p[:, :, None] - prediction) - radius
        violation = np.sum(np.maximum(-gap, 0)**2, axis=(1, 2))
        if hasattr(env, "obstacle_cost"):
            violation += env.obstacle_cost(p, env.types()[i].radius)
        best = np.min(violation)
        task = norm(env.goals()[i] - p).sum(axis=1) + .05 * norm(controls - env.prev_u[i])**2
        candidates = violation <= best + 1e-7
        if best > 1e-6:
            self.fallbacks += 1
        return controls[np.argmin(np.where(candidates, task, np.inf))]

    def risk_cvar(self, env, i, neighbors, positions, velocities, ages):
        typ = env.types()[i]
        targets = self.candidate_targets(env, i)
        controls, p, v = target_rollouts(env, i, targets)
        relative = env.pos[i] - positions
        relative_v = env.vel[i] - velocities
        approach = np.maximum(-np.sum(relative * relative_v, axis=1)
                              / np.maximum(norm(relative) * norm(relative_v), 1e-9), 0)
        radius = typ.radius + np.array([env.types()[j].radius for j in neighbors]) + .1
        current_h = norm(relative)**2 - radius**2 * (1 + approach)
        sigma = .05 + .15 * ages + env.noise_bound * Config.DT**2
        angles = np.arange(32) * (2 * np.pi / 32)
        offsets = np.column_stack((np.cos(angles), np.sin(angles)))
        samples = positions[None] + Config.DT * velocities + 2 * sigma[None, :, None] * offsets[:, None]
        next_relative = p[:, 0, None, None] - samples[None]
        next_v = v[:, 0, None] - velocities
        approaching = np.maximum(-np.sum((p[:, 0, None] - positions) * next_v, axis=-1)
                                 / np.maximum(norm(p[:, 0, None] - positions) * norm(next_v), 1e-9), 0)
        sample_h = np.sum(next_relative**2, axis=-1) - radius**2 * (1 + approaching[:, None])
        sorted_h = np.sort(sample_h, axis=1)
        chosen = None
        tracking = norm(controls - project_speed((preferred_velocity(env, i) - env.vel[i]) / .5, typ.max_accel))**2
        for beta in (.03125, .0625, .125, .25):
            tail = sorted_h[:, :max(1, round(beta * 32))].mean(axis=1)
            feasible = np.all(tail >= (1 - .3 * self.tuning) * current_h, axis=1)
            if feasible.any():
                chosen = int(np.argmin(np.where(feasible, tracking, np.inf)))
                break
        if chosen is None:
            self.fallbacks += 1
            chosen = int(np.argmax(sorted_h[:, 0].min(axis=1)))
        return controls[chosen]

    def path_integral(self, env, i, neighbors, positions, velocities, ages):
        typ = env.types()[i]
        horizon, count = 16, 96
        reference = project_speed((preferred_velocity(env, i) - env.vel[i]) / .5, typ.max_accel)
        prior = self.warm[i].copy()
        prior = .5 * prior + .5 * reference
        noise = self.rng.normal(0, .65 * typ.max_accel, (count, horizon, 2))
        noise[:, 1:] = .7 * noise[:, :-1] + .3 * noise[:, 1:]
        noise[0] = 0
        command = project_speed(prior + noise, typ.max_accel)
        radius = typ.radius + np.array([env.types()[j].radius for j in neighbors]) + .15
        if self.name == "UA-MPPI":
            normal, bound = reciprocal_planes(env.pos[i], env.vel[i], positions, velocities, radius)
            a = -Config.DT * normal
            b = normal @ env.vel[i] - bound
            polygon, limits = control_polygon(env.vel[i], typ)
            center = quadratic_projection(prior[0], np.vstack((polygon, a)), np.r_[limits, b])
            if center is not None:
                room = np.maximum(b - a @ center, 0)
                deviation = np.min(room / np.maximum(norm(a), 1e-9) / 2.326)
                command = project_speed(center + np.minimum(deviation, .65 * typ.max_accel) * noise / max(typ.max_accel, 1e-9), typ.max_accel)
            else:
                self.fallbacks += 1
        # The unscented state quadrature has a central state and +/- axes.
        sigma_p = .04 + .12 * float(np.max(ages))
        state_offsets = np.vstack((np.zeros((1, 4)), np.eye(4), -np.eye(4))) * np.sqrt(4.5) * np.array([sigma_p, sigma_p, .04, .04])
        quantile = float(ndtri(.99)) if self.name == "C2U-MPPI" else 0.0
        costs = path_costs(env, i, command, state_offsets, positions, velocities, radius,
                           ages, quantile, self.tuning * 70)
        # Exponential weights use the risk-sensitive sigma-point mean/variance.
        risk_cost = costs.mean(axis=1) + .3 * costs.std(axis=1)
        weight = np.exp(-np.minimum((risk_cost - risk_cost.min()) / 4., 700))
        weight /= weight.sum()
        updated = np.einsum("c,chd->hd", weight, command)
        self.warm[i, :-1] = updated[1:]
        self.warm[i, -1] = updated[-1]
        return project_speed(updated[0], typ.max_accel)

    def multiple_priorities(self, env, graph):
        active = np.flatnonzero(env.active_mask())
        orders = (active, active[::-1], active[np.argsort([env.types()[i].max_speed for i in active])])
        alternatives = []
        for order in orders:
            actions = np.zeros_like(env.pos)
            committed = {}
            losses = 0.
            for i in order:
                neighbors = graph[i]
                controls, p, v = target_rollouts(env, i, self.candidate_targets(env, i))
                objective = norm(env.goals()[i] - p).sum(axis=1)
                if neighbors:
                    positions, velocities, _ = observed(env, neighbors)
                    times = Config.DT * np.arange(1, p.shape[1] + 1)
                    prediction = np.stack([committed.get(j, positions[k] + times[:, None] * velocities[k])
                                           for k, j in enumerate(neighbors)], axis=1)
                    radius = env.types()[i].radius + np.array([env.types()[j].radius for j in neighbors]) + .2
                    violation = np.maximum(radius - norm(p[:, :, None] - prediction), 0)
                    objective += 1000 * (violation**2).sum(axis=(1, 2))
                if hasattr(env, "obstacle_cost"):
                    objective += env.obstacle_cost(p, env.types()[i].radius)
                best = int(objective.argmin())
                actions[i], committed[i] = controls[best], p[best]
                losses += objective[best]
            alternatives.append((losses, actions))
        self.plans = len(active)
        return min(alternatives, key=lambda x: x[0])[1]


def build_baseline(name, tuning=1.0):
    if name not in METHODS:
        raise ValueError(f"Unknown recent baseline {name}")
    if name == "GCBF+":
        from .neural import GraphBarrierPolicy
        return GraphBarrierPolicy(tuning)
    return RecentController(name, tuning)
