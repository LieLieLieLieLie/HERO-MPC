# HERO-MPC

This repository contains the simulation code and cached experimental results for:

**HERO-MPC: Heterogeneity-Aware Role-Orchestrated Safe Model Predictive Control for Industrial Multi-Agent Systems**

HERO-MPC is a distributed safe MPC framework for heterogeneous industrial multi-agent fleets. It represents each agent with a capability vector, constructs local capability graphs, assigns conflict-aware role scores, and evaluates receding-horizon actions with adaptive graph safety tubes.

## Highlights

- Heterogeneous agent capabilities: radius, speed, acceleration, braking, sensing range, latency, and class-priority bias.
- Role-orchestrated right-of-way modulation for yielding, priority passing, and guarding behavior.
- Adaptive graph safety tube with braking, latency, and density-aware margins.
- Fixed-team, open-team, scalability, sensitivity, and ablation experiments.
- Cached tables and figures used for paper-level analysis.

## Repository Structure

```text
.
├── main.py                         # experiment runner
├── config.py                       # global parameters and agent types
├── envs.py                         # heterogeneous fleet simulation environment
├── controllers.py                  # HERO-MPC, ablations, and baselines
├── metrics.py                      # metrics and table utilities
├── visualize.py                    # plotting utilities
├── refresh_figures_from_cache.py   # regenerate figures from cached results
├── archive_results.py              # archive result folders
├── baselines.md                    # baseline implementation notes
├── cmds.md                         # command notes
└── results/
    ├── figures/                    # generated figures
    ├── tables/                     # CSV/LaTeX summary tables
    ├── logs/                       # raw JSON experiment logs
    └── models/                     # cached result objects
```

## Installation

The code was tested with Python 3.10. Create an environment and install the dependencies:

```bash
pip install -r requirements.txt
```

or install them manually:

```bash
pip install numpy matplotlib
```

## Quick Start

Run a quick smoke test:

```bash
python main.py fast
```

Run the main fixed-team comparison:

```bash
python main.py exp1
```

Run scalability experiments:

```bash
python main.py exp2
```

Run dynamic open-team generalization with joining/dropping agents and an unseen crawler type:

```bash
python main.py open
```

Run the full experiment suite:

```bash
python main.py full
```

## Regenerating Figures From Cached Results

The repository includes cached results under `results/`. To regenerate figures without rerunning simulations:

```bash
python refresh_figures_from_cache.py --results-dir results
```

Key generated figures include:

- `results/figures/combined_trajectories.pdf`
- `results/figures/combined_risk_dashboard.pdf`
- `results/figures/exp2_scalability.pdf`
- `results/figures/sensitivity_heatmap.pdf`

## Compared Methods

The implemented methods include:

- `HERO-MPC`
- `w/o Roles`
- `w/o Adaptive Tube`
- `GNN-MBRL-MPC`
- `D-GCBF-PPO`
- `GCBF+-MPC`
- `SCDMPC`
- `Linear MPC`

See `baselines.md` for details on the baseline design and implementation rationale.

## Citation

If you find this repository useful, please cite the paper:

```bibtex
@article{yin2026herompc,
  title={HERO-MPC: Heterogeneity-Aware Role-Orchestrated Safe Model Predictive Control for Industrial Multi-Agent Systems},
  author={Yin, Zilong and Lin, Yangzhi},
  journal={IEEE Transactions on Industrial Informatics},
  year={2026},
  note={Under review}
}
```

