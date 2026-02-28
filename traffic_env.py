"""Multi-agent SUMO traffic environment compatible with RLlib."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import gymnasium as gym
import numpy as np
from ray.rllib.env.multi_agent_env import MultiAgentEnv

from config import CONFIG, Config, total_obs_dim
from network_generator import generate_network_files


def _ensure_sumo_tools() -> None:
    """Ensure SUMO tools are on the Python path."""

    sumo_home = os.environ.get("SUMO_HOME")
    if not sumo_home:
        raise RuntimeError(
            "SUMO_HOME is not set. Please set SUMO_HOME to your SUMO installation root."
        )
    sumo_home_path = Path(sumo_home)
    tools_path = sumo_home_path / "tools"
    if not tools_path.exists():
        tools_path = sumo_home_path / "share" / "sumo" / "tools"
    if not tools_path.exists():
        raise RuntimeError(
            "SUMO tools directory not found. Ensure SUMO_HOME points to a valid SUMO installation."
        )
    if str(tools_path) not in sys.path:
        sys.path.append(str(tools_path))


def _resolve_sumo_binary(gui: bool) -> str:
    sumo_home = os.environ.get("SUMO_HOME")
    if not sumo_home:
        return checkBinary("sumo-gui" if gui else "sumo")
    sumo_home_path = Path(sumo_home)
    candidates = [
        sumo_home_path / "bin",
        sumo_home_path.parent / "bin",
        sumo_home_path.parent.parent / "bin",
    ]
    binary_name = "sumo-gui" if gui else "sumo"
    for bin_dir in candidates:
        candidate = bin_dir / binary_name
        if candidate.exists():
            return str(candidate)
    return checkBinary(binary_name)


_ensure_sumo_tools()

import traci  # noqa: E402
from sumolib import checkBinary  # noqa: E402


@dataclass
class AgentState:
    """Holds per-agent state for minimum green enforcement."""

    last_switch_time: float = 0.0
    switched_this_step: bool = False


class TrafficMultiAgentEnv(MultiAgentEnv):
    """Multi-agent traffic signal control environment using SUMO."""

    def __init__(self, env_config: Dict):
        super().__init__()
        self.config: Config = env_config.get("config", CONFIG)
        self.gui: bool = env_config.get("gui", False)
        self.centralized: bool = env_config.get(
            "centralized_critic", self.config.enable_centralized_critic
        )
        self.curriculum: bool = env_config.get(
            "curriculum", self.config.enable_curriculum
        )
        self.vehicle_schedule: List[int] = env_config.get(
            "vehicle_schedule", [self.config.min_vehicles, self.config.max_vehicles]
        )
        self.sumo_cfg_file: Path = Path(
            env_config.get("sumo_cfg_file", self.config.sumo_cfg_file)
        )
        self.route_file: Path = Path(
            env_config.get("route_file", self.config.route_file)
        )
        self.net_file: Path = Path(env_config.get("net_file", self.config.net_file))

        self.agent_ids: List[str] = []
        self.tl_ids: List[str] = []
        self.lanes_per_tl: Dict[str, List[str]] = {}
        self.neighbors: Dict[str, List[str]] = {}
        self.phase_counts: Dict[str, int] = {}
        self.phase_states: Dict[str, List[str]] = {}
        self.downstream_lanes: Dict[str, List[str]] = {}
        self.agent_state: Dict[str, AgentState] = {}
        self.episode_index: int = 0
        self._recent_mean_queue: List[float] = []
        self._stable_since: float | None = None
        self._reroute_enabled: bool = False
        self._last_reroute_time: float = -1e9
        self._last_reroute_count: int = 0

        self._obs_dim = None
        self._action_space = gym.spaces.Discrete(2)

    @property
    def observation_space(self) -> gym.spaces.Box:
        """Return the observation space shared by all agents."""

        if self._obs_dim is None:
            self._obs_dim = total_obs_dim(self.config, agent_count=4)
        return gym.spaces.Box(
            low=0.0, high=1.0, shape=(self._obs_dim,), dtype=np.float32
        )

    @property
    def action_space(self) -> gym.spaces.Discrete:
        """Return the action space shared by all agents."""

        return self._action_space

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Reset the SUMO simulation and return initial observations."""

        if traci.isLoaded():
            traci.close()

        if self.curriculum and self.vehicle_schedule:
            stage = min(
                self.episode_index // self.config.curriculum_stage_episodes,
                len(self.vehicle_schedule) - 1,
            )
            generate_network_files(
                self.config,
                vehicle_count=self.vehicle_schedule[stage],
                seed=self.config.random_seed + self.episode_index,
            )

        self._start_sumo()
        self._initialize_agents()
        self._recent_mean_queue = []
        self._stable_since = None
        self._reroute_enabled = False
        self._last_reroute_time = -1e9
        self._last_reroute_count = 0

        self.episode_index += 1
        observations = self._collect_observations()
        return observations, {}

    def step(self, action_dict: Dict[str, int]):
        """Apply actions, advance SUMO, and return the environment step output."""

        self._apply_actions(action_dict)
        traci.simulationStep()

        observations = self._collect_observations()
        rewards, info = self._compute_rewards()
        self._update_stability(info)
        self._maybe_reroute()
        info["reroute_enabled"] = float(self._reroute_enabled)
        info["reroute_count"] = float(self._last_reroute_count)

        done = self._check_done()
        done_dict = {agent_id: done for agent_id in self.agent_ids}
        done_dict["__all__"] = done
        info_dict = {agent_id: info for agent_id in self.agent_ids}

        if done:
            traci.close()

        return observations, rewards, done_dict, info_dict

    def close(self) -> None:
        """Close the SUMO simulation."""

        if traci.isLoaded():
            traci.close()

    def _start_sumo(self) -> None:
        """Start a SUMO simulation process."""

        sumo_binary = _resolve_sumo_binary(self.gui)
        seed = self.config.random_seed + self.episode_index
        cmd = [
            sumo_binary,
            "-c",
            str(self.sumo_cfg_file),
            "--no-warnings",
            "true",
            "--seed",
            str(seed),
        ]
        traci.start(cmd)

    def _initialize_agents(self) -> None:
        """Detect traffic lights and build agent metadata."""

        self.tl_ids = sorted(traci.trafficlight.getIDList())
        self.agent_ids = [f"intersection_{i}" for i in range(len(self.tl_ids))]
        self.agent_state = {agent_id: AgentState() for agent_id in self.agent_ids}

        for tl_id, agent_id in zip(self.tl_ids, self.agent_ids):
            lanes = list(dict.fromkeys(traci.trafficlight.getControlledLanes(tl_id)))
            if not lanes:
                lanes = traci.lane.getIDList()[: self.config.max_incoming_lanes]
            if len(lanes) >= self.config.max_incoming_lanes:
                lanes = lanes[: self.config.max_incoming_lanes]
            else:
                lanes = lanes + [lanes[-1]] * (
                    self.config.max_incoming_lanes - len(lanes)
                )
            self.lanes_per_tl[agent_id] = lanes

            phases = traci.trafficlight.getAllProgramLogics(tl_id)[0].phases
            self.phase_counts[agent_id] = min(len(phases), self.config.max_phases)
            self.phase_states[agent_id] = [phase.state for phase in phases]

        self.neighbors = self._compute_neighbors()
        self.downstream_lanes = self._build_downstream_map()

    def _compute_neighbors(self) -> Dict[str, List[str]]:
        """Compute neighbor intersections based on spatial distance."""

        positions: Dict[str, Tuple[float, float]] = {}
        for tl_id, agent_id in zip(self.tl_ids, self.agent_ids):
            positions[agent_id] = traci.junction.getPosition(tl_id)

        neighbors: Dict[str, List[str]] = {}
        threshold = self.config.block_size_m * 1.5
        for agent_id, pos in positions.items():
            distances = []
            for other_id, other_pos in positions.items():
                if other_id == agent_id:
                    continue
                dist = np.linalg.norm(np.array(pos) - np.array(other_pos))
                if dist <= threshold:
                    distances.append((dist, other_id))
            distances.sort(key=lambda item: item[0])
            neighbor_ids = [item[1] for item in distances][: self.config.max_neighbors]
            if len(neighbor_ids) < self.config.max_neighbors:
                neighbor_ids += [""] * (self.config.max_neighbors - len(neighbor_ids))
            neighbors[agent_id] = neighbor_ids
        return neighbors

    def _build_downstream_map(self) -> Dict[str, List[str]]:
        downstream: Dict[str, List[str]] = {}
        for lanes in self.lanes_per_tl.values():
            for lane_id in lanes:
                if lane_id in downstream:
                    continue
                links = traci.lane.getLinks(lane_id)
                outgoing: List[str] = []
                for link in links:
                    if not link:
                        continue
                    out_lane = link[0]
                    if out_lane and out_lane not in outgoing:
                        outgoing.append(out_lane)
                downstream[lane_id] = outgoing
        return downstream

    def _get_phase_state(self, agent_id: str, phase_index: int) -> str:
        states = self.phase_states.get(agent_id, [])
        if not states:
            return ""
        return states[min(phase_index, len(states) - 1)]

    def _downstream_occupancies(self, lanes: List[str]) -> List[float]:
        occupancies: List[float] = []
        for lane_id in lanes:
            outgoing = self.downstream_lanes.get(lane_id, [])
            if not outgoing:
                occupancies.append(0.0)
                continue
            occ_values = [traci.lane.getLastStepOccupancy(out_lane) for out_lane in outgoing]
            occupancies.append(float(max(occ_values)) if occ_values else 0.0)
        return occupancies

    def _downstream_queues(self, lanes: List[str]) -> List[float]:
        queues: List[float] = []
        for lane_id in lanes:
            outgoing = self.downstream_lanes.get(lane_id, [])
            if not outgoing:
                queues.append(0.0)
                continue
            queue_values = [
                traci.lane.getLastStepHaltingNumber(out_lane) for out_lane in outgoing
            ]
            queues.append(float(max(queue_values)) if queue_values else 0.0)
        return queues

    def _apply_actions(self, action_dict: Dict[str, int]) -> None:
        """Apply agent actions with minimum green enforcement."""

        sim_time = traci.simulation.getTime()
        for (tl_id, agent_id) in zip(self.tl_ids, self.agent_ids):
            self.agent_state[agent_id].switched_this_step = False
            current_phase = traci.trafficlight.getPhase(tl_id)
            phase_state = self._get_phase_state(agent_id, current_phase)
            spent = traci.trafficlight.getSpentDuration(tl_id)
            phase_count = self.phase_counts[agent_id]
            if "y" in phase_state:
                if spent >= self.config.yellow_s:
                    next_phase = (current_phase + 1) % max(phase_count, 1)
                    traci.trafficlight.setPhase(tl_id, next_phase)
                continue
            if phase_state and all(ch == "r" for ch in phase_state):
                if spent >= self.config.all_red_s:
                    next_phase = (current_phase + 1) % max(phase_count, 1)
                    traci.trafficlight.setPhase(tl_id, next_phase)
                continue
            action = action_dict.get(agent_id, 0)
            if action == 1:
                last_switch = self.agent_state[agent_id].last_switch_time
                if (
                    sim_time - last_switch >= self.config.min_green_s
                    and spent >= self.config.min_green_s
                ):
                    next_phase = (current_phase + 1) % max(phase_count, 1)
                    traci.trafficlight.setPhase(tl_id, next_phase)
                    self.agent_state[agent_id].last_switch_time = sim_time
                    self.agent_state[agent_id].switched_this_step = True
            elif spent >= self.config.max_green_s:
                next_phase = (current_phase + 1) % max(phase_count, 1)
                traci.trafficlight.setPhase(tl_id, next_phase)
                self.agent_state[agent_id].last_switch_time = sim_time

    def _collect_observations(self) -> Dict[str, np.ndarray]:
        """Collect observations for each agent."""

        local_obs = {}
        for agent_id in self.agent_ids:
            lanes = self.lanes_per_tl[agent_id]
            queue_lengths = [
                traci.lane.getLastStepHaltingNumber(lane_id) for lane_id in lanes
            ]
            downstream_occ = self._downstream_occupancies(lanes)
            waiting_time = sum(
                traci.lane.getWaitingTime(lane_id) for lane_id in lanes
            )
            speeds = [traci.lane.getLastStepMeanSpeed(lane_id) for lane_id in lanes]
            valid_speeds = [s for s in speeds if s >= 0.0]
            avg_speed = float(np.mean(valid_speeds)) if valid_speeds else 0.0

            phase = traci.trafficlight.getPhase(
                self.tl_ids[self.agent_ids.index(agent_id)]
            )
            phase_one_hot = np.zeros(self.config.max_phases, dtype=np.float32)
            phase_index = min(phase, self.config.max_phases - 1)
            phase_one_hot[phase_index] = 1.0

            neighbor_queues = []
            for neighbor_id in self.neighbors[agent_id]:
                if neighbor_id == "":
                    neighbor_queues.append(0.0)
                    continue
                neighbor_lanes = self.lanes_per_tl[neighbor_id]
                neighbor_queue = sum(
                    traci.lane.getLastStepHaltingNumber(lane_id)
                    for lane_id in neighbor_lanes
                )
                neighbor_queues.append(float(neighbor_queue))

            local_vector = np.concatenate(
                [
                    np.array(queue_lengths, dtype=np.float32)
                    / self.config.max_queue,
                    np.array(downstream_occ, dtype=np.float32),
                    np.array([waiting_time / self.config.max_wait_time], dtype=np.float32),
                    np.array([avg_speed / self.config.max_speed], dtype=np.float32),
                    phase_one_hot,
                    np.array(neighbor_queues, dtype=np.float32) / self.config.max_queue,
                ]
            )
            local_obs[agent_id] = np.clip(local_vector, 0.0, 1.0)

        if not self.centralized:
            return local_obs

        ordered_ids = self.agent_ids
        global_state = np.concatenate([local_obs[agent_id] for agent_id in ordered_ids])
        global_state = np.clip(global_state, 0.0, 1.0)
        observations = {}
        for agent_id in self.agent_ids:
            obs = np.concatenate([local_obs[agent_id], global_state])
            observations[agent_id] = obs.astype(np.float32)
        return observations

    def _compute_rewards(self) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Compute per-agent rewards and global metrics."""

        rewards: Dict[str, float] = {}
        total_waiting = 0.0
        total_queue = 0.0
        phase_switch_penalty = 0.0
        total_spillback_occ = 0.0
        total_spillback_queue = 0.0
        total_spillback_penalty = 0.0

        sim_time = traci.simulation.getTime()
        for (tl_id, agent_id) in zip(self.tl_ids, self.agent_ids):
            lanes = self.lanes_per_tl[agent_id]
            waiting_time = sum(
                traci.lane.getWaitingTime(lane_id) for lane_id in lanes
            )
            queue_length = sum(
                traci.lane.getLastStepHaltingNumber(lane_id) for lane_id in lanes
            )
            downstream_occ = self._downstream_occupancies(lanes)
            downstream_queue = self._downstream_queues(lanes)
            spillback_occ = float(np.mean(downstream_occ)) if downstream_occ else 0.0
            spillback_queue = (
                float(np.mean(downstream_queue)) if downstream_queue else 0.0
            )
            spillback_occ_excess = max(
                0.0, spillback_occ - self.config.spillback_occ_threshold
            )
            spillback_queue_excess = max(
                0.0, spillback_queue - self.config.spillback_queue_threshold
            )
            spillback_penalty = (
                self.config.spillback_occ_weight * spillback_occ_excess
                + self.config.spillback_queue_weight
                * (spillback_queue_excess / max(self.config.max_queue, 1.0))
            )
            switch_penalty = 1.0 if self.agent_state[agent_id].switched_this_step else 0.0

            reward = -(
                self.config.reward_alpha * waiting_time
                + self.config.reward_beta * queue_length
                + self.config.reward_gamma * switch_penalty
                + spillback_penalty
            )
            rewards[agent_id] = float(reward)

            total_waiting += waiting_time
            total_queue += queue_length
            phase_switch_penalty += switch_penalty
            total_spillback_occ += spillback_occ
            total_spillback_queue += spillback_queue
            total_spillback_penalty += spillback_penalty

        info = {
            "global_reward": float(sum(rewards.values())),
            "mean_waiting_time": float(total_waiting / max(len(self.agent_ids), 1)),
            "mean_queue_length": float(total_queue / max(len(self.agent_ids), 1)),
            "phase_switch_penalty": float(phase_switch_penalty),
            "mean_downstream_occupancy": float(
                total_spillback_occ / max(len(self.agent_ids), 1)
            ),
            "mean_downstream_queue": float(
                total_spillback_queue / max(len(self.agent_ids), 1)
            ),
            "spillback_penalty": float(total_spillback_penalty),
        }
        return rewards, info

    def _update_stability(self, info: Dict[str, float]) -> None:
        mean_queue = info.get("mean_queue_length", 0.0)
        norm_queue = mean_queue / max(self.config.max_queue, 1.0)
        self._recent_mean_queue.append(norm_queue)
        if len(self._recent_mean_queue) > self.config.stability_window:
            self._recent_mean_queue.pop(0)
        if len(self._recent_mean_queue) < self.config.stability_window:
            self._stable_since = None
            self._reroute_enabled = False
            return
        stability_std = float(np.std(self._recent_mean_queue))
        if stability_std <= self.config.stability_std_threshold:
            if self._stable_since is None:
                self._stable_since = traci.simulation.getTime()
        else:
            self._stable_since = None
        if self._stable_since is None:
            self._reroute_enabled = False
        else:
            self._reroute_enabled = (
                traci.simulation.getTime() - self._stable_since
                >= self.config.stability_hold_s
            )

    def _maybe_reroute(self) -> None:
        if not self._reroute_enabled:
            self._last_reroute_count = 0
            return
        sim_time = traci.simulation.getTime()
        if sim_time - self._last_reroute_time < self.config.reroute_interval_s:
            self._last_reroute_count = 0
            return
        rerouted = 0
        for veh_id in traci.vehicle.getIDList():
            lane_id = traci.vehicle.getLaneID(veh_id)
            if not lane_id:
                continue
            occupancy = traci.lane.getLastStepOccupancy(lane_id)
            speed = traci.vehicle.getSpeed(veh_id)
            if (
                occupancy >= self.config.reroute_max_occupancy
                or speed <= self.config.reroute_min_speed
            ):
                traci.vehicle.rerouteTraveltime(veh_id)
                rerouted += 1
                if rerouted >= self.config.max_reroutes_per_step:
                    break
        self._last_reroute_time = sim_time
        self._last_reroute_count = rerouted

    def _check_done(self) -> bool:
        """Check termination conditions."""

        sim_time = traci.simulation.getTime()
        no_vehicles = traci.simulation.getMinExpectedNumber() == 0
        return sim_time >= self.config.sim_duration_s or no_vehicles
