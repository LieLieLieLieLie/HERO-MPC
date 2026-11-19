# HERO-MPC baseline design

The implemented baselines are selected to cover top-journal SOTA directions that are closest to heterogeneous safe multi-agent MPC.

## 1. GCBF+-MPC

Top-journal source:

- S. Zhang, O. So, K. Garg, and C. Fan, "GCBF+: A Neural Graph Control Barrier Function Framework for Distributed Safe Multi-Agent Control," IEEE Transactions on Robotics, 2025.
- Project page: https://mit-realm.github.io/gcbfplus/
- arXiv: https://arxiv.org/abs/2401.14554
- DOI page: https://dl.acm.org/doi/abs/10.1109/TRO.2025.3530348

Why it is a strong baseline:

GCBF+ is one of the most relevant recent SOTA methods for scalable distributed safe multi-agent control. It uses graph neural networks to parameterize graph control barrier functions and supports large-scale local-information safety.

Implementation in this code:

`GCBF+-MPC` instantiates the same comparison principle in our simulator: graph-local safety shielding using CBF-like distance and time-to-collision terms, combined with a local MPC-style nominal tracking layer. To make the comparison fair, it is adapted to our heterogeneous scenario with type-aware radius, latency-aware margin, TTC braking, and tangential bypass terms. It still does not use HERO-MPC's role orchestration or adaptive capability tube.

## 2. GNN-MBRL-MPC

Frontier source:

- H. Chen, "Graph Neural Networks with Model-based Reinforcement Learning for Multi-agent Systems," arXiv, 2024.
- arXiv: https://arxiv.org/abs/2407.09249

Why it is a strong baseline:

This line combines graph neural prediction with model-based planning/CEM-MPC, which is close to the current learning-based MPC frontier for interactive multi-agent control.

Implementation in this code:

`GNN-MBRL-MPC` uses graph-local rollout scoring with type-aware interaction prediction and a CEM/MPC-style discrete action search. It captures interaction-aware predictive planning, but it does not include HERO-MPC's role orchestration or adaptive safety tube.

## 3. D-GCBF-PPO

Frontier source:

- S. Zhang, O. So, M. Black, and C. Fan, "Discrete GCBF Proximal Policy Optimization for Multi-agent Safe Optimal Control," ICLR, 2025.
- Publication list: https://aeroastro.mit.edu/realm/publications/

Why it is a strong baseline:

This is a recent safe MARL direction that combines graph CBF safety with policy optimization, making it a stronger learning-control baseline than a pure nominal MPC.

Implementation in this code:

`D-GCBF-PPO` is implemented as a decentralized discrete policy prior with graph-CBF-style shielding. It uses local graph density and heterogeneous capability priorities to mimic a trained safe policy, but it has no explicit HERO role orchestration layer and no adaptive capability tube optimization.

## 4. SCDMPC

Top-journal source:

- H. Wei, C. Liu, and Y. Shi, "Scalable and Constrained Consensus in Multiagent Systems: Distributed Model Predictive Control-Based Approaches," IEEE Transactions on Industrial Informatics.
- IEEE Xplore: https://ieeexplore.ieee.org/document/10374434/

Why it is a strong baseline:

This line represents scalable constrained distributed MPC for multi-agent systems with local coupling and dynamic network participation. It is a natural top-journal MPC baseline for our open-team and scalability experiments.

Implementation in this code:

`SCDMPC` uses local nominal tracking plus neighbor-based constrained repulsion. To avoid an unfairly weak comparison, it is adapted with heterogeneous agent radii, fixed safety margins, and TTC-aware braking. It keeps the distributed MPC flavor but removes HERO-MPC's role layer, adaptive heterogeneity tube, and capability graph risk shaping.

## 5. Linear MPC

Purpose:

This is the classical constrained nominal tracking baseline. It shows what happens when agents track goals without interaction-aware graph safety or heterogeneity-aware constraint tightening.

## 6. Ablation baselines

`w/o Roles`:

Removes dynamic role orchestration. Agents still use adaptive safety margins but no longer distinguish priority/yield/guardian behavior from heterogeneous capabilities and local urgency.

`w/o Adaptive Tube`:

Keeps role orchestration but replaces heterogeneity-aware tube margins with a fixed safety margin. This isolates the contribution of capability-conditioned safety tightening.

## Recommended paper comparison groups

Main comparison:

```text
HERO-MPC
w/o Roles
w/o Adaptive Tube
GNN-MBRL-MPC
D-GCBF-PPO
GCBF+-MPC
SCDMPC
Linear MPC
```

Scalability comparison:

```text
HERO-MPC
GNN-MBRL-MPC
D-GCBF-PPO
GCBF+-MPC
SCDMPC
Linear MPC
```

Open-team generalization:

Use `python main.py open`, which enables dynamic join/drop and the unseen `crawler` type.
