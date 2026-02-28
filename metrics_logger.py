"""Utility class for logging training and evaluation metrics."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt


@dataclass
class MetricsLogger:
    """Tracks and saves per-episode and per-step metrics."""

    output_csv: Path
    smoothing_factor: float = 0.9
    enable_smoothing: bool = True
    headers: List[str] = field(default_factory=list)
    rows: List[Dict[str, float]] = field(default_factory=list)
    smoothed_values: Dict[str, float] = field(default_factory=dict)
    step_headers: List[str] = field(default_factory=list)
    step_rows: List[Dict[str, float]] = field(default_factory=list)

    def log_episode(self, metrics: Dict[str, float]) -> None:
        """Log metrics for a single episode."""

        if not self.headers:
            self.headers = list(metrics.keys())

        if self.enable_smoothing:
            metrics = self._apply_smoothing(metrics)

        self.rows.append(metrics)

    def log_step(self, metrics: Dict[str, float]) -> None:
        """Log metrics for a single simulation step."""

        if not self.step_headers:
            self.step_headers = list(metrics.keys())
        self.step_rows.append(metrics)

    def _apply_smoothing(self, metrics: Dict[str, float]) -> Dict[str, float]:
        """Apply exponential moving average to numeric metrics."""

        smoothed = {}
        for key, value in metrics.items():
            if key not in self.smoothed_values:
                self.smoothed_values[key] = value
            else:
                self.smoothed_values[key] = (
                    self.smoothing_factor * self.smoothed_values[key]
                    + (1 - self.smoothing_factor) * value
                )
            smoothed[key] = self.smoothed_values[key]
        return smoothed

    def save(self) -> None:
        """Persist metrics to CSV."""

        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with self.output_csv.open("w", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=self.headers)
            writer.writeheader()
            for row in self.rows:
                writer.writerow(row)

    def save_steps(self, output_path: Optional[Path] = None) -> None:
        """Persist per-step metrics to CSV."""

        if not self.step_rows:
            return
        output_path = output_path or self.output_csv.with_name(
            self.output_csv.stem + "_steps.csv"
        )
        with output_path.open("w", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=self.step_headers)
            writer.writeheader()
            for row in self.step_rows:
                writer.writerow(row)

    def plot(self, output_path: Optional[Path] = None) -> None:
        """Generate a line plot of tracked metrics."""

        if not self.rows:
            return

        output_path = output_path or self.output_csv.with_suffix(".png")
        episodes = range(1, len(self.rows) + 1)

        plt.figure(figsize=(10, 6))
        for key in self.headers:
            values = [row.get(key, 0.0) for row in self.rows]
            plt.plot(list(episodes), values, label=key)
        plt.xlabel("Episode")
        plt.ylabel("Value")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
