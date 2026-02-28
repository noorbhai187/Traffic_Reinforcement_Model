"""Evaluate fixed-time and RL-based traffic signal control."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import ray
from ray.rllib.algorithms.ppo import PPOConfig

from config import CONFIG, Config
from fixed_time_controller import FixedTimeController
from network_generator import generate_if_missing
from traffic_env import TrafficMultiAgentEnv, traci


def _load_checkpoint(models_dir: Path) -> Path:
    """Load the most recent checkpoint path."""

    latest_path = models_dir / "latest_checkpoint.txt"
    if latest_path.exists():
        return Path(latest_path.read_text(encoding="utf-8").strip())

    checkpoints = list(models_dir.glob("checkpoint_*"))
    if not checkpoints:
        raise FileNotFoundError("No checkpoints found. Run training first.")
    return sorted(checkpoints)[-1]


def _build_algo(config: Config, env_config: Dict) -> PPOConfig:
    """Build a PPO algorithm instance."""

    temp_env = TrafficMultiAgentEnv(env_config)
    obs_space = temp_env.observation_space
    act_space = temp_env.action_space
    temp_env.close()

    policies = {
        config.shared_policy_id: (
            None,
            obs_space,
            act_space,
            {},
        )
    }

    return (
        PPOConfig()
        .environment(env=TrafficMultiAgentEnv, env_config=env_config)
        .framework("torch")
        .rollouts(num_rollout_workers=0)
        .multi_agent(
            policies=policies,
            policy_mapping_fn=lambda agent_id, *args, **kwargs: config.shared_policy_id,
        )
    )


def _run_episode_rl(algo, env: TrafficMultiAgentEnv) -> Tuple[float, float, float]:
    """Run a single RL-controlled episode."""

    obs, _ = env.reset()
    done = {"__all__": False}
    waiting_times = []
    queue_lengths = []
    throughput = 0.0

    policy = algo.get_policy(CONFIG.shared_policy_id)

    while not done["__all__"]:
        actions = {
            agent_id: policy.compute_single_action(obs[agent_id])[0]
            for agent_id in env.agent_ids
        }
        obs, _, done, infos = env.step(actions)
        info = list(infos.values())[0]
        waiting_times.append(info["mean_waiting_time"])
        queue_lengths.append(info["mean_queue_length"])
        throughput += float(traci.simulation.getArrivedNumber())

    return (
        float(np.mean(waiting_times)),
        float(np.mean(queue_lengths)),
        throughput,
    )


def _run_episode_fixed(env: TrafficMultiAgentEnv) -> Tuple[float, float, float]:
    """Run a single fixed-time controlled episode."""

    obs, _ = env.reset()
    done = {"__all__": False}
    waiting_times = []
    queue_lengths = []
    throughput = 0.0

    controller = FixedTimeController(phase_duration_s=30)
    controller.reset(env.agent_ids)

    while not done["__all__"]:
        sim_time = traci.simulation.getTime()
        actions = controller.compute_actions(env.agent_ids, sim_time)
        obs, _, done, infos = env.step(actions)
        info = list(infos.values())[0]
        waiting_times.append(info["mean_waiting_time"])
        queue_lengths.append(info["mean_queue_length"])
        throughput += float(traci.simulation.getArrivedNumber())

    return (
        float(np.mean(waiting_times)),
        float(np.mean(queue_lengths)),
        throughput,
    )


def main() -> None:
    """Entry point for evaluation."""

    config = CONFIG
    generate_if_missing(config)

    ray.init(ignore_reinit_error=True, include_dashboard=False, num_cpus=1)

    env_config = {
        "config": config,
        "sumo_cfg_file": config.sumo_cfg_file,
        "route_file": config.route_file,
        "net_file": config.net_file,
        "centralized_critic": config.enable_centralized_critic,
        "curriculum": False,
    }

    algo = _build_algo(config, env_config).build()
    checkpoint = _load_checkpoint(config.models_dir)
    algo.restore(str(checkpoint))

    rl_metrics = []
    fixed_metrics = []

    for _ in range(5):
        env = TrafficMultiAgentEnv(env_config)
        rl_metrics.append(_run_episode_rl(algo, env))
        env.close()

    for _ in range(5):
        env = TrafficMultiAgentEnv(env_config)
        fixed_metrics.append(_run_episode_fixed(env))
        env.close()

    rl_wait = float(np.mean([m[0] for m in rl_metrics]))
    rl_queue = float(np.mean([m[1] for m in rl_metrics]))
    rl_throughput = float(np.mean([m[2] for m in rl_metrics]))

    fixed_wait = float(np.mean([m[0] for m in fixed_metrics]))
    fixed_queue = float(np.mean([m[1] for m in fixed_metrics]))
    fixed_throughput = float(np.mean([m[2] for m in fixed_metrics]))

    improvement = ((fixed_wait - rl_wait) / max(fixed_wait, 1e-6)) * 100.0

    results_path = config.results_dir / "results.csv"
    with results_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["controller", "avg_waiting_time", "avg_queue_length", "throughput"])
        writer.writerow(["fixed_time", fixed_wait, fixed_queue, fixed_throughput])
        writer.writerow(["rl", rl_wait, rl_queue, rl_throughput])

    plt.figure(figsize=(8, 5))
    labels = ["Waiting Time", "Queue Length", "Throughput"]
    fixed_values = [fixed_wait, fixed_queue, fixed_throughput]
    rl_values = [rl_wait, rl_queue, rl_throughput]
    x = np.arange(len(labels))
    width = 0.35
    plt.bar(x - width / 2, fixed_values, width, label="Fixed-Time")
    plt.bar(x + width / 2, rl_values, width, label="RL")
    plt.xticks(x, labels)
    plt.ylabel("Value")
    plt.title("Fixed-Time vs RL Performance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(config.results_dir / "comparison.png")
    plt.close()

    print(f"Fixed-Time Avg Waiting: {fixed_wait:.1f} sec")
    print(f"RL Avg Waiting: {rl_wait:.1f} sec")
    print(f"Improvement: {improvement:.1f}%")

    algo.stop()
    ray.shutdown()


if __name__ == "__main__":
    main()
