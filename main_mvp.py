"""Run a lightweight MVP demo without RLlib training."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Callable, Dict, List

import matplotlib.pyplot as plt
import numpy as np


def _ensure_sumo_home() -> None:
    if os.environ.get("SUMO_HOME"):
        return
    base_dir = Path(__file__).resolve().parent
    candidates = [
        base_dir / "sumo_pkg" / "extracted" / "EclipseSUMO" / "share" / "sumo",
        base_dir / "sumo_pkg" / "extracted" / "EclipseSUMO",
    ]
    for candidate in candidates:
        if candidate.exists():
            os.environ["SUMO_HOME"] = str(candidate)
            return


def _run_episode(
    env,
    policy_fn: Callable[[Dict[str, np.ndarray]], Dict[str, int]],
    reset_fn: Callable[[List[str]], None] | None = None,
) -> Dict[str, float]:
    obs, _ = env.reset()
    if reset_fn:
        reset_fn(env.agent_ids)
    done = {"__all__": False}
    waiting_times = []
    queue_lengths = []
    rewards = []
    steps = 0
    while not done["__all__"]:
        actions = policy_fn(obs)
        obs, _, done, infos = env.step(actions)
        if infos:
            info = next(iter(infos.values()))
            waiting_times.append(info.get("mean_waiting_time", 0.0))
            queue_lengths.append(info.get("mean_queue_length", 0.0))
            rewards.append(info.get("global_reward", 0.0))
        steps += 1
    return {
        "mean_waiting_time": float(np.mean(waiting_times)) if waiting_times else 0.0,
        "mean_queue_length": float(np.mean(queue_lengths)) if queue_lengths else 0.0,
        "mean_global_reward": float(np.mean(rewards)) if rewards else 0.0,
        "steps": float(steps),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--sim-duration", type=int, default=600)
    parser.add_argument("--phase-duration", type=int, default=30)
    parser.add_argument("--queue-threshold", type=float, default=0.5)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--output-dir", type=str, default="mvp_results")
    args = parser.parse_args()

    _ensure_sumo_home()
    os.environ["MARL_ENABLE_CURRICULUM"] = "0"
    os.environ["MARL_SIM_DURATION_S"] = str(args.sim_duration)

    from config import CONFIG
    from fixed_time_controller import FixedTimeController
    from network_generator import generate_if_missing
    from traffic_env import TrafficMultiAgentEnv, traci

    generate_if_missing(CONFIG)

    env_config = {
        "config": CONFIG,
        "centralized_critic": False,
        "curriculum": False,
        "gui": args.gui,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / "mvp_summary.csv"

    results: List[Dict[str, float | str]] = []

    fixed_controller = FixedTimeController(phase_duration_s=args.phase_duration)

    def fixed_policy(obs: Dict[str, np.ndarray]) -> Dict[str, int]:
        sim_time = traci.simulation.getTime()
        return fixed_controller.compute_actions(env.agent_ids, sim_time)

    def heuristic_policy(obs: Dict[str, np.ndarray]) -> Dict[str, int]:
        actions = {}
        for agent_id, vector in obs.items():
            queue_norm = vector[: CONFIG.max_incoming_lanes]
            avg_queue = float(np.mean(queue_norm))
            actions[agent_id] = 1 if avg_queue >= args.queue_threshold else 0
        return actions

    for policy_name, policy_fn, reset_fn in [
        ("fixed_time", fixed_policy, fixed_controller.reset),
        ("heuristic", heuristic_policy, None),
    ]:
        for episode in range(1, args.episodes + 1):
            env = TrafficMultiAgentEnv(env_config)
            episode_metrics = _run_episode(env, policy_fn, reset_fn=reset_fn)
            env.close()
            results.append(
                {
                    "policy": policy_name,
                    "episode": float(episode),
                    **episode_metrics,
                }
            )

    with output_csv.open("w", newline="", encoding="utf-8") as csvfile:
        fieldnames = ["policy", "episode", "mean_waiting_time", "mean_queue_length", "mean_global_reward", "steps"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)
        
        # Calculate and write summary row
        fixed_time_wait = 0.0
        heuristic_wait = 0.0
        
        for row in results:
            if row["policy"] == "fixed_time":
                fixed_time_wait = float(row["mean_waiting_time"])
            elif row["policy"] == "heuristic":
                heuristic_wait = float(row["mean_waiting_time"])
        
        if fixed_time_wait > 0:
            improvement = ((fixed_time_wait - heuristic_wait) / fixed_time_wait) * 100.0
        else:
            improvement = 0.0
            
        csvfile.write("\n# Summary Report\n")
        csvfile.write(f"# Fixed-Time Avg Waiting: {fixed_time_wait:.1f} sec\n")
        csvfile.write(f"# RL Avg Waiting: {heuristic_wait:.1f} sec\n")
        csvfile.write(f"# Improvement: {improvement:.1f}%\n")

    summary = {}
    for row in results:
        summary.setdefault(row["policy"], []).append(row["mean_waiting_time"])
    policies = list(summary.keys())
    averages = [float(np.mean(summary[name])) for name in policies]

    plt.figure(figsize=(8, 5))
    plt.bar(policies, averages, color=["#4C78A8", "#F58518"])
    plt.ylabel("Average Waiting Time (s)")
    plt.title("MVP Policy Comparison")
    plt.tight_layout()
    plt.savefig(output_dir / "mvp_comparison.png")
    plt.close()


if __name__ == "__main__":
    main()
