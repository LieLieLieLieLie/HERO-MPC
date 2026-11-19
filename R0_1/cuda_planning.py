"""CUDA kernels for the planar candidate, path-integral and barrier planners."""

import numpy as np
import warp as wp

from config import Config


DEVICE = "cuda:0"
DT = Config.DT


def device_name():
    if not wp.is_cuda_available():
        raise RuntimeError("CROS-MPC experiments require a CUDA-capable NVIDIA GPU.")
    return wp.get_device(DEVICE).name


def upload(values, dtype=wp.float32):
    host_dtype = np.float32 if dtype != wp.int32 else np.int32
    return wp.array(np.ascontiguousarray(values, dtype=host_dtype), dtype=dtype, device=DEVICE)


@wp.func
def limited(v: wp.vec2, maximum: float):
    return v * wp.min(1.0, maximum / wp.max(wp.length(v), 1.0e-12))


@wp.kernel
def _target_rollout(position: wp.vec2, velocity: wp.vec2, goal: wp.vec2,
                    speed_limit: float, acceleration: float, braking: float, dt: float,
                    horizon: int, targets: wp.array(dtype=wp.vec2),
                    command: wp.array(dtype=wp.vec2),
                    positions: wp.array2d(dtype=wp.vec2), velocities: wp.array2d(dtype=wp.vec2)):
    i = wp.tid()
    p = position
    v = velocity
    for h in range(horizon):
        remaining = wp.max(wp.length(goal - p) - 0.4, 0.0)
        target = limited(targets[i], wp.min(speed_limit, wp.sqrt(2.0 * braking * remaining)))
        u = limited((target - v) * 2.0, acceleration)
        if h == 0:
            command[i] = u
        v = limited(v + dt * u, speed_limit)
        p += dt * v
        positions[i, h] = p
        velocities[i, h] = v


def _vec(x):
    return wp.vec2(float(x[0]), float(x[1]))


def rollout_arrays(position, velocity, goal, typ, targets, horizon):
    candidates = len(targets)
    command = wp.empty(candidates, dtype=wp.vec2, device=DEVICE)
    p = wp.empty((candidates, horizon), dtype=wp.vec2, device=DEVICE)
    v = wp.empty_like(p)
    wp.launch(_target_rollout, dim=candidates, device=DEVICE, inputs=[
        _vec(position), _vec(velocity), _vec(goal), typ.max_speed, typ.max_accel,
        min(typ.max_accel, typ.max_decel), DT, horizon, upload(targets, wp.vec2), command, p, v])
    return command, p, v


def target_rollouts(env, i, targets, horizon=16):
    arrays = rollout_arrays(env.pos[i], env.vel[i], env.goals()[i], env.types()[i], targets, horizon)
    return tuple(array.numpy() for array in arrays)


@wp.kernel
def _hero_score(command: wp.array(dtype=wp.vec2), p: wp.array2d(dtype=wp.vec2),
                v: wp.array2d(dtype=wp.vec2), goal: wp.vec2, previous: wp.vec2,
                target_speed: float, footprint: float, dt: float, horizon: int,
                neighbor_count: int, obs_p: wp.array(dtype=wp.vec2),
                obs_v: wp.array(dtype=wp.vec2), margins: wp.array(dtype=float),
                radii: wp.array(dtype=float), first_requirement: wp.array(dtype=float),
                yielding: wp.array(dtype=float), continuation: int,
                walls: wp.array(dtype=wp.vec4), wall_count: int, risk_weight: float,
                lateral_axis: int, lane_center: float, rack_weight: float, lane_weight: float,
                result: wp.array2d(dtype=float)):
    candidate = wp.tid()
    effort = command[candidate]
    change = effort - previous
    score = float(horizon) * (0.08 * wp.dot(effort, effort) + 0.10 * wp.dot(change, change))
    risk_max = float(0.0)
    first_ok = int(1)
    preview_ok = int(1)
    recovery = float(1.0e6)
    for h in range(horizon):
        point = p[candidate,h]
        velocity = v[candidate,h]
        speed = wp.length(velocity)
        score += wp.length(goal - point) + 0.18 * wp.abs(speed - target_speed)
        if lateral_axis >= 0:
            lateral_offset = wp.max(0.0, wp.abs(point[lateral_axis] - lane_center) - 0.8)
            score += lane_weight * lateral_offset * lateral_offset
        for k in range(wall_count):
            wall = walls[k]
            dx = wp.abs(point[0] - wall[0]) - wall[2]
            dy = wp.abs(point[1] - wall[1]) - wall[3]
            gap = wp.length(wp.vec2(wp.max(0.0, dx), wp.max(0.0, dy)))
            gap += wp.min(0.0, wp.max(dx, dy)) - footprint
            wall_penalty = wp.max(0.0, 0.6 - gap)
            score += rack_weight * wall_penalty * wall_penalty
            if h < 8 and gap < 0.12:
                preview_ok = 0
            if h < 6:
                recovery = wp.min(recovery, gap)
        for k in range(neighbor_count):
            prediction = obs_p[k] + (float(h) + 1.0) * dt * obs_v[k]
            delta = prediction - point
            distance = wp.length(delta)
            direction = delta / wp.max(distance, 1.0e-12)
            closing = wp.dot(direction, velocity - obs_v[k])
            time_loss = float(0.0)
            if closing > 1.0e-6:
                time_loss = wp.max(2.2 - wp.max(0.0, distance - margins[k]) / closing, 0.0)
            proximity = wp.max(margins[k] + 1.2 - distance, 0.0)
            risk = proximity * proximity + 0.65 * time_loss * time_loss
            risk_max = wp.max(risk_max, risk)
            score += risk_weight * risk
            if risk > 1.0e-8:
                approach = wp.max(wp.dot(direction, velocity), 0.0)
                score += 0.65 * yielding[k] * (0.25 * speed + 0.70 * approach)
            if h == 0 and distance <= first_requirement[k]:
                first_ok = 0
            gap = distance - radii[k]
            if continuation == 1 and h < 10 and gap < 0.18:
                preview_ok = 0
            if h < 6:
                recovery = wp.min(recovery, gap)
    result[candidate, 0] = score
    result[candidate, 1] = risk_max
    result[candidate, 2] = float(first_ok)
    result[candidate, 3] = float(preview_ok)
    result[candidate, 4] = recovery
    result[candidate, 5] = command[candidate][0]
    result[candidate, 6] = command[candidate][1]


def hero_candidates(env, i, goal, typ, targets, obs_p, obs_v, margins, radii, required,
                    yielding, continuation, risk_weight=12.0, waiting_release=True,
                    rack_weight=250.0, lane_weight=85.0):
    horizon = Config.HORIZON
    command, p, v = rollout_arrays(env.pos[i], env.vel[i], goal, typ, targets, horizon)
    walls = getattr(env, "wall_boxes", np.empty((0, 4), dtype=float))
    if waiting_release and hasattr(env, "risk_weight"):
        risk_weight *= env.risk_weight(i) / 12.0
    lateral_axis, lane_center = env.lane_reference(i) if hasattr(env, "lane_reference") else (-1, 0.)
    result = wp.empty((len(targets), 7), dtype=wp.float32, device=DEVICE)
    wp.launch(_hero_score, dim=len(targets), device=DEVICE, inputs=[
        command, p, v, _vec(goal), _vec(env.prev_u[i]), 0.82 * typ.max_speed, typ.radius,
        DT, horizon, len(radii), upload(obs_p, wp.vec2), upload(obs_v, wp.vec2), upload(margins),
        upload(radii), upload(required), upload(yielding), int(continuation),
        upload(walls, wp.vec4), len(walls), risk_weight, lateral_axis, lane_center,
        rack_weight, lane_weight, result])
    return result.numpy()


@wp.kernel
def _valid_controls(candidates: wp.array(dtype=wp.vec2), normals: wp.array(dtype=wp.vec2),
                    bounds: wp.array(dtype=float), count: int, result: wp.array(dtype=wp.int32)):
    i = wp.tid()
    valid = int(1)
    for j in range(count):
        if wp.dot(candidates[i], normals[j]) > bounds[j] + 3.0e-7:
            valid = 0
    result[i] = valid


def feasible_controls(candidates, matrix, bound):
    result = wp.empty(len(candidates), dtype=wp.int32, device=DEVICE)
    wp.launch(_valid_controls, dim=len(candidates), device=DEVICE, inputs=[
        upload(candidates, wp.vec2), upload(matrix, wp.vec2), upload(bound), len(bound), result])
    return result.numpy().astype(bool)


@wp.kernel
def _path_cost(position: wp.vec2, velocity: wp.vec2, goal: wp.vec2, max_speed: float,
               dt: float, horizon: int, control: wp.array2d(dtype=wp.vec2),
               position_sigma: wp.array(dtype=wp.vec2), velocity_sigma: wp.array(dtype=wp.vec2),
               obs_p: wp.array(dtype=wp.vec2), obs_v: wp.array(dtype=wp.vec2),
               radius: wp.array(dtype=float), ages: wp.array(dtype=float), neighbor_count: int,
               quantile: float, risk_weight: float, costs: wp.array2d(dtype=float)):
    candidate, sigma = wp.tid()
    p = position + position_sigma[sigma]
    v = velocity + velocity_sigma[sigma]
    total = float(0.0)
    for h in range(horizon):
        u = control[candidate,h]
        v = limited(v + dt * u, max_speed)
        p += dt * v
        t = float(h+1) * dt
        total += wp.length(goal - p) + 0.03 * wp.dot(u, u)
        for k in range(neighbor_count):
            obstacle = obs_p[k] + t * obs_v[k]
            padding = radius[k] + quantile * (0.05 + 0.15 * ages[k] + 0.10 * t * t)
            overlap = wp.max(padding + 0.5 - wp.length(p - obstacle), 0.0)
            total += risk_weight * overlap * overlap
    costs[candidate,sigma] = total


def path_costs(env, i, commands, offsets, positions, velocities, radii, ages, quantile, risk_weight):
    shape = (len(commands), len(offsets))
    result = wp.empty(shape, dtype=wp.float32, device=DEVICE)
    wp.launch(_path_cost, dim=shape, device=DEVICE, inputs=[
        _vec(env.pos[i]), _vec(env.vel[i]), _vec(env.goals()[i]), env.types()[i].max_speed,
        DT, commands.shape[1], upload(commands, wp.vec2), upload(offsets[:, :2], wp.vec2),
        upload(offsets[:, 2:], wp.vec2), upload(positions, wp.vec2), upload(velocities, wp.vec2),
        upload(radii), upload(ages), len(radii), quantile, risk_weight, result])
    return result.numpy()
