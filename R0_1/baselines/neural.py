"""CUDA inference of the published GCBF+ DoubleIntegrator checkpoint.

The network operations follow the MIT-REALM GNN and deterministic actor. The
conversion command verifies this implementation against the same JAX tensor
operations before writing the portable array archive.
"""

from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_are
import warp as wp

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None

from controllers import BaseController
from cuda_planning import DEVICE, device_name, upload
from revised import norm, project_speed


WEIGHTS = Path(__file__).parent / "weights" / "gcbfplus_double_integrator.npz"


@wp.kernel(enable_backward=False)
def _dense_layer(inputs: wp.array2d(dtype=float), weights: wp.array2d(dtype=float),
                 bias: wp.array(dtype=float), output: wp.array2d(dtype=float)):
    row, column = wp.tid()
    result = bias[column]
    for feature in range(inputs.shape[1]):
        result += inputs[row, feature] * weights[feature, column]
    output[row, column] = result


def graph_actor(weights, nodes, edges, senders, receivers, agent_count, xp=np, cuda_dense=False):
    def dense(value, prefix):
        if cuda_dense:
            kernel = weights[prefix + "/kernel"]
            bias = weights[prefix + "/bias"]
            result = wp.empty((len(value), bias.shape[0]), dtype=float, device=DEVICE)
            wp.launch(_dense_layer, result.shape, inputs=[upload(value), kernel, bias, result], device=DEVICE)
            return result.numpy()
        return value @ xp.asarray(weights[prefix + "/kernel"]) + xp.asarray(weights[prefix + "/bias"])

    def mlp(value, prefix):
        hidden = dense(value, prefix + "/Dense_0")
        return dense(torch.relu(hidden) if xp is torch else xp.maximum(hidden, 0), prefix + "/Dense_1")

    root = "params/GNN_0/GNNLayer_0/"
    messages = mlp(xp.concatenate((edges, nodes[senders], nodes[receivers]), axis=-1), root + "msg")
    messages = dense(messages, root + "Dense_0")
    gates = dense(mlp(messages, root + "attn"), root + "Dense_1")[:, 0]
    if xp is np:
        maximum = np.full(len(nodes), -np.inf)
        np.maximum.at(maximum, receivers, gates)
        attention = np.exp(gates - maximum[receivers])
        denominator = np.zeros(len(nodes))
        np.add.at(denominator, receivers, attention)
        attention /= denominator[receivers]
        aggregate = np.zeros((len(nodes), messages.shape[1]), dtype=messages.dtype)
        np.add.at(aggregate, receivers, attention[:, None] * messages)
    elif xp is torch:
        maximum = torch.full((len(nodes),), -torch.inf, device=nodes.device)
        maximum.scatter_reduce_(0, receivers, gates, reduce="amax", include_self=True)
        attention = torch.exp(gates - maximum[receivers])
        denominator = torch.zeros(len(nodes), device=nodes.device)
        denominator.scatter_add_(0, receivers, attention)
        aggregate = torch.zeros((len(nodes), messages.shape[1]), device=nodes.device)
        aggregate.index_add_(0, receivers, attention[:, None] * messages / denominator[receivers, None])
    else:
        import jax.ops
        maximum = jax.ops.segment_max(gates, receivers, num_segments=len(nodes))
        attention = xp.exp(gates - maximum[receivers])
        denominator = jax.ops.segment_sum(attention, receivers, num_segments=len(nodes))
        aggregate = jax.ops.segment_sum(attention[:, None] * messages / denominator[receivers, None],
                                        receivers, num_segments=len(nodes))
    features = mlp(xp.concatenate((nodes, aggregate), axis=-1), root + "update")
    features = dense(features, root + "Dense_2")[:agent_count]
    head = mlp(features, "params/PolicyHead")
    return xp.tanh(dense(head, "params/OutputDense"))


class GraphBarrierPolicy(BaseController):
    name = "GCBF+"

    def __init__(self, tuning=1.0):
        device_name()
        self.torch_cuda = torch is not None and torch.cuda.is_available()
        with np.load(WEIGHTS) as archive:
            if self.torch_cuda:
                self.weights = {key: torch.as_tensor(archive[key], device="cuda") for key in archive.files}
            else:
                self.weights = {key: upload(archive[key]) for key in archive.files}
        self.tuning = tuning
        dt, mass = .03, .1
        a = np.eye(4)
        a[:2, 2:] = np.eye(2) * dt
        b = np.vstack((np.zeros((2, 2)), np.eye(2) * dt / mass))
        p = solve_discrete_are(a, b, 5 * np.eye(4), np.eye(2))
        self.gain = np.linalg.solve(np.eye(2) + b.T @ p @ b, b.T @ p @ a)

    def act(self, env):
        active = np.flatnonzero(env.active_mask())
        actions = np.zeros_like(env.pos)
        if not len(active):
            return actions
        graph = env.graph()
        count = len(active)
        index = {i: k for k, i in enumerate(active)}
        nodes = np.zeros((count * 2, 3), dtype=np.float32)
        nodes[:count, 2] = 1
        nodes[count:, 1] = 1
        edges, senders, receivers = [], [], []
        # Radius-normalized edges present the homogeneous policy with the same
        # contact threshold while retaining the physical acceleration limits.
        for i in active:
            row = index[i]
            ri = env.types()[i].radius
            for j in graph[i]:
                pj, vj, age = env.observe(j)
                length_scale = .1 / (ri + env.types()[j].radius)
                delta_p = (env.pos[i] - pj) * length_scale
                if norm(delta_p) >= .5:
                    continue
                delta_v = (env.vel[i] - vj) * length_scale * 5
                edges.append(np.r_[delta_p, delta_v])
                senders.append(index[j])
                receivers.append(row)
            error = env.pos[i] - env.goals()[i]
            length_scale = .05 / ri
            delta_p = project_speed(error * length_scale, .5)
            edges.append(np.r_[delta_p, env.vel[i] * length_scale * 5])
            senders.append(count + row)
            receivers.append(row)
        edges = np.asarray(edges, dtype=np.float32)
        if self.torch_cuda:
            with torch.inference_mode():
                correction = graph_actor(self.weights, torch.as_tensor(nodes, device="cuda"),
                                         torch.as_tensor(edges, device="cuda"),
                                         torch.as_tensor(senders, device="cuda"),
                                         torch.as_tensor(receivers, device="cuda"), count, torch).cpu().numpy()
        else:
            correction = graph_actor(self.weights, nodes, edges, np.asarray(senders), np.asarray(receivers),
                                     count, cuda_dense=True)
        for row, i in enumerate(active):
            typ = env.types()[i]
            length_scale = .05 / typ.radius
            error = project_speed((env.pos[i] - env.goals()[i]) * length_scale, .5)
            state_error = np.r_[error, env.vel[i] * length_scale * 5]
            magnitude = max(norm(state_error), 1e-9)
            state_error *= min(1., .5 / magnitude)
            nominal_force = np.clip(-self.gain @ state_error, -1, 1)
            force = self.tuning * 2 * correction[row] + nominal_force
            acceleration = force / .1 * (.2**2 / length_scale)
            actions[i] = project_speed(acceleration, typ.max_accel)
        return actions


def convert_checkpoint():
    import json
    import pickle
    import jax
    import jax.numpy as jnp
    source = Path(__file__).parent / "sources" / "gcbfplus" / "pretrained" / "DoubleIntegrator" / "gcbf+" / "models" / "1000" / "actor.pkl"
    original = pickle.loads(source.read_bytes())
    arrays = {}

    def flatten(dictionary, prefix=""):
        for key, value in dictionary.items():
            path = prefix + "/" + key if prefix else key
            if isinstance(value, dict):
                flatten(value, path)
            else:
                arrays[path] = np.asarray(value)
    flatten(original)
    rng = np.random.default_rng(421)
    nodes = rng.normal(size=(12, 3)).astype(np.float32)
    edges = rng.normal(size=(32, 4)).astype(np.float32)
    senders = rng.integers(0, 12, 32)
    receivers = rng.integers(0, 12, 32)
    actual = graph_actor(arrays, nodes, edges, senders, receivers, 6)
    expected = np.asarray(graph_actor(arrays, jnp.asarray(nodes), jnp.asarray(edges),
                                     jnp.asarray(senders), jnp.asarray(receivers), 6, jnp))
    error = float(np.max(np.abs(actual - expected)))
    assert error < 2e-5, error
    WEIGHTS.parent.mkdir(exist_ok=True)
    np.savez_compressed(WEIGHTS, **arrays)
    (WEIGHTS.parent / "conversion.json").write_text(json.dumps({
        "source_commit": "fb449907bdbf981aa10f0edfecca02663ddc8037",
        "jax_version": jax.__version__, "max_absolute_output_difference": error,
        "parameters": sum(value.size for value in arrays.values())}, indent=2))
    print(error, WEIGHTS)


if __name__ == "__main__":
    convert_checkpoint()
