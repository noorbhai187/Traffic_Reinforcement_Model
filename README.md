# Multi-Agent Traffic Signal Optimization (SUMO + RLlib PPO)

## Project Overview
This project implements a simulation-only Multi-Agent Reinforcement Learning (MARL) system for adaptive traffic signal control on a 2x2 grid network. Each intersection is an agent trained with PPO in Ray RLlib using a Gymnasium-compatible multi-agent environment and a PyTorch backend.

## System Architecture Diagram
```
                   +---------------------------+
                   |    main_train.py          |
                   |  PPO (RLlib, PyTorch)     |
                   +-------------+-------------+
                                 |
                                 v
                   +---------------------------+
                   |  TrafficMultiAgentEnv     |
                   |  (traffic_env.py)         |
                   +-------------+-------------+
                                 |
                +----------------+----------------+
                |                                 |
                v                                 v
     +---------------------+           +---------------------+
     | SUMO Simulation     |           | Metrics Logger      |
     | (grid.net.xml etc.) |           | (metrics_logger.py) |
     +---------------------+           +---------------------+
```

## Installation Steps
1. Create a Python 3.10+ environment.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Install SUMO and set `SUMO_HOME`.

## SUMO Installation
On macOS with Homebrew:
```
brew install sumo
```
Then set:
```
export SUMO_HOME=/opt/homebrew/Cellar/sumo/<version>/share/sumo
```

If `SUMO_HOME` is not set, network generation and the environment will raise a helpful error.

## How to Generate the Network
Network files are generated automatically when running training or evaluation. To generate explicitly:
```
python network_generator.py
```

## How to Train
```
python main_train.py
```
Checkpoints are saved to `models/` every 10 iterations. Training curves are logged to `training_metrics.csv` and `training_curves.png`.

## How to Evaluate
```
python main_evaluate.py
```
This runs 5 episodes each for fixed-time and RL policies, saves `results.csv`, and generates `comparison.png`.

## MVP Demo (No Training Required)
```
python main_mvp.py --episodes 3 --sim-duration 600
```
This produces `mvp_results/mvp_summary.csv` and `mvp_results/mvp_comparison.png`.

## Web Demo Dashboard
```
python web_app.py --episodes 3 --sim-duration 600 --port 8000
```
Open `http://localhost:8000/web_app/index.html` to view the dashboard.

## Expected Training Time
Small 2x2 grid experiments typically finish 100 iterations within 10–20 minutes on a laptop, depending on SUMO and CPU performance.

## Example Output Metrics
```
Fixed-Time Avg Waiting: 54.2 sec
RL Avg Waiting: 38.1 sec
Improvement: 29.7%
```

## Troubleshooting
- SUMO errors: verify `SUMO_HOME` and that `netgenerate`, `duarouter`, and `randomTrips.py` exist.
- Missing checkpoints: run training before evaluation.
- Slow training: reduce `num_iterations` in `config.py`.
