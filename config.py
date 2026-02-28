"""Central configuration for the traffic MARL project."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """Holds all constants used across the project."""

    project_root: Path = Path(__file__).resolve().parent
    sumo_files_dir: Path = project_root / "sumo_files"
    models_dir: Path = project_root / "models"
    results_dir: Path = project_root

    net_file: Path = sumo_files_dir / "grid.net.xml"
    route_file: Path = sumo_files_dir / "routes.rou.xml"
    sumo_cfg_file: Path = sumo_files_dir / "network.sumocfg"

    grid_size: int = 2
    block_size_m: int = 300
    default_lanes: int = 1

    sim_duration_s: int = 3600
    step_length_s: int = 5
    min_green_s: int = 15
    yellow_s: int = 3
    all_red_s: int = 1
    max_green_s: int = 60

    min_vehicles: int = 200
    max_vehicles: int = 400

    random_seed: int = 42

    max_incoming_lanes: int = 4
    max_neighbors: int = 4
    max_phases: int = 4

    max_queue: float = 20.0
    max_wait_time: float = 300.0
    max_speed: float = 13.9

    reward_alpha: float = 1.0
    reward_beta: float = 0.5
    reward_gamma: float = 0.1
    spillback_occ_weight: float = 0.4
    spillback_queue_weight: float = 0.2
    spillback_occ_threshold: float = 0.8
    spillback_queue_threshold: float = 10.0

    train_batch_size: int = 4000
    sgd_minibatch_size: int = 256
    learning_rate: float = 5e-4
    gamma: float = 0.99
    clip_param: float = 0.2
    num_sgd_iter: int = 10
    num_iterations: int = 100
    checkpoint_every: int = 10

    shared_policy_id: str = "shared_policy"

    enable_centralized_critic: bool = True
    enable_curriculum: bool = True
    enable_reward_smoothing: bool = True
    curriculum_stage_episodes: int = 25
    stability_window: int = 20
    stability_std_threshold: float = 0.1
    stability_hold_s: int = 60
    reroute_interval_s: int = 60
    reroute_min_speed: float = 2.0
    reroute_max_occupancy: float = 0.85
    max_reroutes_per_step: int = 50


def base_obs_dim(config: Config) -> int:
    """Compute the base observation dimension without global features."""

    return (
        config.max_incoming_lanes
        + 1
        + 1
        + config.max_phases
        + config.max_neighbors
        + config.max_incoming_lanes
    )


def total_obs_dim(config: Config, agent_count: int) -> int:
    """Compute the final observation dimension including centralized critic."""

    local_dim = base_obs_dim(config)
    if config.enable_centralized_critic:
        return local_dim + local_dim * agent_count
    return local_dim


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    return int(value)

def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "y"}


CONFIG = Config(
    sim_duration_s=_env_int("MARL_SIM_DURATION_S", 3600),
    train_batch_size=_env_int("MARL_TRAIN_BATCH_SIZE", 4000),
    num_iterations=_env_int("MARL_NUM_ITERATIONS", 100),
    checkpoint_every=_env_int("MARL_CHECKPOINT_EVERY", 10),
    enable_curriculum=_env_bool("MARL_ENABLE_CURRICULUM", True),
)
