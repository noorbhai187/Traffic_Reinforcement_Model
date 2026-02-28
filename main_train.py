"""Train a PPO agent for adaptive traffic signal control."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict

import numpy as np
import ray
from ray.rllib.algorithms.callbacks import DefaultCallbacks
from ray.rllib.algorithms.ppo import PPOConfig

from config import CONFIG, Config
from metrics_logger import MetricsLogger
from network_generator import generate_if_missing
from traffic_env import TrafficMultiAgentEnv


class TrafficCallbacks(DefaultCallbacks):
    """Collect custom metrics for traffic training."""

    def on_episode_start(self, *, worker, base_env, policies, episode, **kwargs):
        episode.user_data["waiting_times"] = []
        episode.user_data["queue_lengths"] = []

    def on_episode_step(self, *, worker, base_env, episode, **kwargs):
        infos = episode.get_infos()
        if not infos:
            return
        for agent_infos in infos.values():
            if not agent_infos:
                continue
            info = list(agent_infos.values())[-1]
            episode.user_data["waiting_times"].append(info.get("mean_waiting_time", 0.0))
            episode.user_data["queue_lengths"].append(info.get("mean_queue_length", 0.0))

    def on_episode_end(self, *, worker, base_env, policies, episode, **kwargs):
        waiting = episode.user_data.get("waiting_times", [])
        queues = episode.user_data.get("queue_lengths", [])
        if waiting:
            episode.custom_metrics["mean_waiting_time"] = float(np.mean(waiting))
        if queues:
            episode.custom_metrics["mean_queue_length"] = float(np.mean(queues))


def _build_env_config(config: Config) -> Dict:
    """Build environment configuration dictionary."""

    return {
        "config": config,
        "sumo_cfg_file": config.sumo_cfg_file,
        "route_file": config.route_file,
        "net_file": config.net_file,
        "centralized_critic": config.enable_centralized_critic,
        "curriculum": config.enable_curriculum,
        "vehicle_schedule": [
            config.min_vehicles,
            (config.min_vehicles + config.max_vehicles) // 2,
            config.max_vehicles,
        ],
    }


def main() -> None:
    """Entry point for training."""

    config = CONFIG
    random.seed(config.random_seed)
    np.random.seed(config.random_seed)

    generate_if_missing(config)

    ray.init(ignore_reinit_error=True, include_dashboard=False, num_cpus=1)

    env_config = _build_env_config(config)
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

    ppo_config = (
        PPOConfig()
        .environment(
            env=TrafficMultiAgentEnv,
            env_config=env_config,
        )
        .framework("torch")
        .rollouts(num_rollout_workers=0)
        .training(
            train_batch_size=config.train_batch_size,
            sgd_minibatch_size=config.sgd_minibatch_size,
            lr=config.learning_rate,
            gamma=config.gamma,
            clip_param=config.clip_param,
            num_sgd_iter=config.num_sgd_iter,
        )
        .multi_agent(
            policies=policies,
            policy_mapping_fn=lambda agent_id, *args, **kwargs: config.shared_policy_id,
        )
        .callbacks(TrafficCallbacks)
    )

    algo = ppo_config.build()

    logger = MetricsLogger(
        output_csv=config.results_dir / "training_metrics.csv",
        enable_smoothing=config.enable_reward_smoothing,
    )

    num_iterations = int(os.environ.get("MARL_NUM_ITERATIONS", config.num_iterations))
    checkpoint_every = int(
        os.environ.get("MARL_CHECKPOINT_EVERY", config.checkpoint_every)
    )

    for iteration in range(1, num_iterations + 1):
        result = algo.train()
        metrics = {
            "iteration": float(iteration),
            "episode_reward_mean": float(result.get("episode_reward_mean", 0.0)),
            "mean_waiting_time": float(
                result.get("custom_metrics", {}).get("mean_waiting_time", 0.0)
            ),
            "mean_queue_length": float(
                result.get("custom_metrics", {}).get("mean_queue_length", 0.0)
            ),
        }
        logger.log_episode(metrics)

        if iteration % checkpoint_every == 0:
            checkpoint_dir = Path(algo.save(str(config.models_dir)))
            (config.models_dir / "latest_checkpoint.txt").write_text(
                str(checkpoint_dir), encoding="utf-8"
            )

    logger.save()
    logger.plot(config.results_dir / "training_curves.png")

    algo.stop()
    ray.shutdown()


if __name__ == "__main__":
    main()
