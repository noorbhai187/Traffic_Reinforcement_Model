from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


def _ensure_sumo_home(project_root: Path) -> None:
    if os.environ.get("SUMO_HOME"):
        return
    candidates = [
        project_root / "sumo_pkg" / "extracted" / "EclipseSUMO" / "share" / "sumo",
        project_root / "sumo_pkg" / "extracted" / "EclipseSUMO",
    ]
    for candidate in candidates:
        if candidate.exists():
            os.environ["SUMO_HOME"] = str(candidate)
            return


def _run_mvp(project_root: Path, episodes: int, sim_duration: int) -> None:
    script = project_root / "main_mvp.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--episodes",
            str(episodes),
            "--sim-duration",
            str(sim_duration),
        ],
        check=True,
    )


def _read_summary(csv_path: Path) -> List[Dict[str, str]]:
    if not csv_path.exists():
        return []
    with csv_path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _format_float(value: float) -> str:
    return f"{value:.2f}"


def _build_dashboard(project_root: Path, rows: List[Dict[str, str]]) -> None:
    output_dir = project_root / "web_app"
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "index.html"

    by_policy: Dict[str, List[float]] = {}
    by_queue: Dict[str, List[float]] = {}
    by_reward: Dict[str, List[float]] = {}
    for row in rows:
        policy = row.get("policy", "unknown")
        by_policy.setdefault(policy, []).append(float(row.get("mean_waiting_time", 0.0)))
        by_queue.setdefault(policy, []).append(float(row.get("mean_queue_length", 0.0)))
        by_reward.setdefault(policy, []).append(float(row.get("mean_global_reward", 0.0)))

    policies = sorted(by_policy.keys())
    summary_rows = []
    for policy in policies:
        summary_rows.append(
            {
                "policy": policy,
                "avg_wait": sum(by_policy[policy]) / max(len(by_policy[policy]), 1),
                "avg_queue": sum(by_queue[policy]) / max(len(by_queue[policy]), 1),
                "avg_reward": sum(by_reward[policy]) / max(len(by_reward[policy]), 1),
            }
        )

    fixed = next((row for row in summary_rows if row["policy"] == "fixed_time"), None)
    heuristic = next((row for row in summary_rows if row["policy"] == "heuristic"), None)
    improvement = None
    if fixed and heuristic and fixed["avg_wait"] > 0:
        improvement = ((fixed["avg_wait"] - heuristic["avg_wait"]) / fixed["avg_wait"]) * 100.0

    summary_table = "".join(
        f"<tr><td>{row['policy']}</td>"
        f"<td>{_format_float(row['avg_wait'])}</td>"
        f"<td>{_format_float(row['avg_queue'])}</td>"
        f"<td>{_format_float(row['avg_reward'])}</td></tr>"
        for row in summary_rows
    )

    detail_table = "".join(
        f"<tr><td>{row.get('policy','')}</td>"
        f"<td>{row.get('episode','')}</td>"
        f"<td>{_format_float(float(row.get('mean_waiting_time', 0.0)))}</td>"
        f"<td>{_format_float(float(row.get('mean_queue_length', 0.0)))}</td>"
        f"<td>{_format_float(float(row.get('mean_global_reward', 0.0)))}</td></tr>"
        for row in rows
    )

    improvement_text = (
        f"Heuristic policy reduces average waiting time by {_format_float(improvement)}%."
        if improvement is not None
        else "Run the demo to compute policy improvements."
    )

    html = f"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Traffic MARL MVP</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }}
    header {{ padding: 32px 48px; background: linear-gradient(120deg, #1e3a8a, #0ea5e9); }}
    header h1 {{ margin: 0; font-size: 32px; }}
    header p {{ margin: 8px 0 0; max-width: 720px; }}
    main {{ padding: 32px 48px; display: grid; gap: 24px; }}
    .card {{ background: #111827; border-radius: 16px; padding: 20px; box-shadow: 0 20px 40px rgba(15, 23, 42, 0.25); }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 16px; }}
    h2 {{ margin-top: 0; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid #1f2937; text-align: left; }}
    .accent {{ color: #38bdf8; font-weight: 600; }}
    img {{ max-width: 100%; border-radius: 12px; border: 1px solid #1f2937; background: #0b1120; }}
    .pill {{ display: inline-block; padding: 4px 10px; border-radius: 999px; background: #1f2937; margin-right: 8px; }}
    footer {{ padding: 24px 48px; color: #94a3b8; }}
    a {{ color: #7dd3fc; }}
  </style>
</head>
<body>
  <header>
    <h1>Traffic Signal Optimization MVP</h1>
    <p>We simulate a 2×2 city grid in SUMO and compare a fixed-time baseline against a simple adaptive heuristic. This highlights how responsive signal control reduces congestion and improves flow.</p>
  </header>
  <main>
    <section class="card">
      <h2>How It Works</h2>
      <div class="grid">
        <div>
          <span class="pill">Simulation</span>
          <p>SUMO generates realistic traffic on a grid network. Each intersection is a controllable traffic light with multiple phases.</p>
        </div>
        <div>
          <span class="pill">Observation</span>
          <p>Agents observe queue lengths, waiting time, and phase state per intersection. These capture congestion and delay signals.</p>
        </div>
        <div>
          <span class="pill">Action</span>
          <p>Fixed-time cycles on a schedule. The heuristic switches only when average queues exceed a threshold.</p>
        </div>
        <div>
          <span class="pill">Reward</span>
          <p>Lower waiting time and shorter queues translate into higher rewards. This reflects improved throughput and less idling.</p>
        </div>
      </div>
    </section>

    <section class="card">
      <h2>Efficiency Gains</h2>
      <p class="accent">{improvement_text}</p>
      <table>
        <thead>
          <tr>
            <th>Policy</th>
            <th>Avg Waiting Time</th>
            <th>Avg Queue Length</th>
            <th>Avg Global Reward</th>
          </tr>
        </thead>
        <tbody>
          {summary_table}
        </tbody>
      </table>
    </section>

    <section class="card">
      <h2>Comparison Chart</h2>
      <img src="/mvp_results/mvp_comparison.png" alt="Policy Comparison"/>
    </section>

    <section class="card">
      <h2>Episode Details</h2>
      <table>
        <thead>
          <tr>
            <th>Policy</th>
            <th>Episode</th>
            <th>Mean Waiting Time</th>
            <th>Mean Queue Length</th>
            <th>Mean Global Reward</th>
          </tr>
        </thead>
        <tbody>
          {detail_table}
        </tbody>
      </table>
    </section>
  </main>
  <footer>
    <div>Data source: <a href="/mvp_results/mvp_summary.csv">mvp_summary.csv</a></div>
  </footer>
</body>
</html>
"""

    index_path.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--sim-duration", type=int, default=600)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--skip-run", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    _ensure_sumo_home(project_root)
    if not args.skip_run:
        _run_mvp(project_root, args.episodes, args.sim_duration)

    summary_csv = project_root / "mvp_results" / "mvp_summary.csv"
    rows = _read_summary(summary_csv)
    _build_dashboard(project_root, rows)

    os.chdir(project_root)
    from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

    server = ThreadingHTTPServer(("0.0.0.0", args.port), SimpleHTTPRequestHandler)
    print(f"Dashboard running at http://localhost:{args.port}/web_app/index.html")
    server.serve_forever()


if __name__ == "__main__":
    main()
