"""Configuration for CROS-MPC experiments."""

import os
import random
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AgentType:
    name: str
    radius: float
    max_speed: float
    max_accel: float
    max_decel: float
    sense_radius: float
    latency: float
    priority_bias: float


class Config:
    CODE_DIR = os.path.dirname(os.path.abspath(__file__))
    RESULTS_DIR = os.path.join(CODE_DIR, "results")
    FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
    TABLES_DIR = os.path.join(RESULTS_DIR, "tables")
    LOGS_DIR = os.path.join(RESULTS_DIR, "logs")
    MODELS_DIR = os.path.join(RESULTS_DIR, "models")

    for _path in (RESULTS_DIR, FIGURES_DIR, TABLES_DIR, LOGS_DIR, MODELS_DIR):
        os.makedirs(_path, exist_ok=True)

    SEEDS = [2, 7, 13, 23, 37]
    FAST_SEEDS = [2, 7]

    DT = 0.15
    SIM_STEPS = 240
    WORLD_LIMIT = 28.0
    GOAL_RADIUS = 2.0
    COLLISION_BUFFER = 0.05

    DEFAULT_AGENTS = 12
    SCALABILITY_COUNTS = [8, 12, 20]

    HORIZON = 16
    CANDIDATE_ACCELS = [-1.0, -0.45, 0.0, 0.45, 1.0]
    CANDIDATE_ANGLES = [-0.95, -0.45, 0.0, 0.45, 0.95]

    W_GOAL = 1.0
    W_SPEED = 0.18
    W_CTRL = 0.08
    W_SMOOTH = 0.10
    W_RISK = 4.5
    W_ROLE = 0.65
    W_LATENCY = 0.55
    SCALE_RISK_RELIEF = 0.32
    SCALE_PROGRESS_BOOST = 0.55

    BASE_MARGIN = 0.45
    TUBE_BRAKE_GAIN = 0.32
    TUBE_LATENCY_GAIN = 1.15
    TUBE_DENSITY_GAIN = 0.10
    TUBE_DENSITY_CAP = 5
    FIXED_MARGIN = 0.95

    JOIN_STEP = 45
    DROP_STEP = 105

    TYPES = {
        "amr": AgentType("AMR", 0.65, 3.1, 2.1, 2.8, 9.0, 0.10, 0.10),
        "forklift": AgentType("Forklift", 1.05, 2.4, 1.4, 1.9, 8.0, 0.22, 0.45),
        "tugger": AgentType("Tugger", 1.35, 2.0, 1.0, 1.5, 7.5, 0.28, 0.30),
        "microcar": AgentType("Microcar", 0.85, 3.6, 2.7, 3.2, 10.5, 0.08, 0.20),
        "crawler": AgentType("Crawler", 0.95, 1.5, 0.8, 1.1, 6.5, 0.35, 0.05),
    }

    TRAIN_TYPES = ["amr", "forklift", "tugger", "microcar"]
    OPEN_TEAM_TYPES = ["amr", "forklift", "tugger", "microcar", "crawler"]

    METHOD_COLORS = {
        "CROS-MPC": "#D94841",
        "w/o Roles": "#4C78A8",
        "w/o Adaptive Tube": "#72B7B2",
        "GNN-MBRL-MPC": "#B279A2",
        "D-GCBF-PPO": "#E45756",
        "GCBF+-MPC": "#F58518",
        "SCDMPC": "#54A24B",
        "Linear MPC": "#8E6BBE",
    }

    @staticmethod
    def set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
