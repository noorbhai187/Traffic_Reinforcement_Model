"""Deterministic fixed-time controller for traffic lights."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class FixedTimeController:
    """Cycles traffic signal phases at fixed durations."""

    phase_duration_s: int = 30

    def __post_init__(self) -> None:
        self.last_switch_time: Dict[str, float] = {}

    def reset(self, agent_ids: List[str]) -> None:
        """Reset internal timers for a new episode."""

        self.last_switch_time = {agent_id: 0.0 for agent_id in agent_ids}

    def compute_actions(self, agent_ids: List[str], sim_time: float) -> Dict[str, int]:
        """Return action dict based on fixed phase timing."""

        actions = {}
        for agent_id in agent_ids:
            last_time = self.last_switch_time.get(agent_id, 0.0)
            if sim_time - last_time >= self.phase_duration_s:
                actions[agent_id] = 1
                self.last_switch_time[agent_id] = sim_time
            else:
                actions[agent_id] = 0
        return actions
