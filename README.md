# SECMotionModel: Multi-Orbit Satellite Edge Computing Simulation (Heuristics Baseline Branch)

SECMotionModel is a discrete-event simulation (DES) platform built with Python and [SimPy](https://simpy.readthedocs.io/) to model **Multi-Orbit Satellite Edge Computing (SEC)** across **Low Earth Orbit (LEO)**, **Medium Earth Orbit (MEO)**, and **Geostationary Orbit (GEO)** tiers.

This repository maintains two primary branches:
- **`heuristics-baseline` (this branch)**: Layered **Round-Robin** multi-orbit offloading baseline (`BaselineHeuristic`) and multi-algorithm comparison plotting suite (`final/`).
- **`DQN`**: Hierarchical **Federated Deep Reinforcement Learning (FDRL)** task offloader using a Deep Q-Network (`DQNModel`) across `LEO -> MEO -> GEO`.

---

## 🚀 Overview

Ground users (Observers/Vessels) generate heterogeneous computational tasks under dynamic satellite visibility windows. The simulator separates **application-layer task offloading** (*where* a task is executed) from **network-layer inter-satellite link (ISL) routing** (*how* packets reach the chosen target):

- **LEO Tier (Dynamic, TLE-driven)**: Simulated using real Two-Line Element (TLE) orbital mechanics via [Skyfield](https://rhodesmill.org/skyfield/). Only LEO satellites inside the ground coverage dome can act as **Access Points (`AP_LEO`)** receiving tasks directly from ground users; nearby LEO satellites serve as **`CLIENT_LEO`** offloading targets (`1.0x` baseline CPU capacity, 659 km default laser ISL range).
- **MEO Tier (`FOG_MEO`, Static Walker Delta)**: 9 static satellites at 20,000 km arranged in 3 equatorial planes (3 satellites/plane), offering `1.35x` CPU capacity and a `2.0x` deadline multiplier.
- **GEO Tier (`CLOUD_GEO`, Static Geostationary)**: 3 static equatorial satellites at 35,786 km spaced 120° apart (anchored over the simulation location, e.g., Rome), offering `1.50x` CPU capacity and a `3.0x` deadline multiplier.
- **Tier-Aware Links**: Maximum communication range and link bandwidth scale automatically by link pair (`LEO_LEO`, `LEO_MEO`, `LEO_GEO`, `MEO_MEO`, `MEO_GEO`, `GEO_GEO`).

---

## 🔄 Layered Round-Robin Baseline Offloader

On this branch, application-layer offloading is handled by `BaselineHeuristic` (`src/baseline_heuristic/heuristic.py`), enabled via `baseline_heuristic.enabled: true` in `config/config.json5`.

When a task arrives at an Access Point LEO satellite, `predict_offloading_target` executes a **two-stage Layered Round-Robin** selection without model training:
1. **Uniform Layer Selection**: Randomly selects a target orbital tier (`LEO`, `MEO`, or `GEO`) with equal probability (`1/3` each).
2. **Per-Tier Round-Robin Selection**: Filters reachable neighbors to satellites belonging to the chosen tier (excluding local execution on the current server) and selects the next target using an independent per-tier Round-Robin counter (`rr_indices["LEO" | "MEO" | "GEO"]`).
3. **Physical Constraint Validation & Logging**: Checks orbital sunset visibility, task deadline (scaled by `deadline_multiplier_MEO` / `deadline_multiplier_GEO`), and remaining energy budget, logging every decision (`AP_LEO`, `CLIENT_LEO`, `FOG_MEO`, `CLOUD_GEO`, `ACCEPTED`/`REJECTED`, and rejection reason) to `results/baseline_decisions_log_seed<seed>.csv`.

> **Note on Offloading vs. Hop Routing**: `baseline_heuristic.enabled: true` selects the *destination* satellite at the application layer (while `Routing_algorithm.GREEDY: true` delivers packets across ISLs). Separately, `src/routing/multi_tier_round_robin.py` (`Routing_algorithm.ROUND_ROBIN: true`) implements hop-by-hop network-layer round-robin forwarding sorted by tier priority (`GEO > MEO > LEO`).

---

## 📁 Project Structure

```text
SECMotionModel/
├── src/
│   ├── main.py                         # Primary entry point for single simulation runs
│   ├── launcher.py                     # Legacy multiprocessing runner for SIMS_SETS/ configs
│   ├── baseline_heuristic/
│   │   ├── __init__.py                 # Baseline package exports
│   │   └── heuristic.py                # Layered Round-Robin multi-orbit baseline offloader
│   ├── classes/
│   │   ├── EdgeServer.py               # Satellite compute/network queues, energy model & baseline/FDRL hooks
│   │   ├── Satellite.py                # TLE-based LEO orbital mechanics via Skyfield
│   │   ├── StaticSatellite.py          # Static MEO/GEO constellation, tier classification & ISL specs
│   │   ├── Task.py                     # Task definitions, demands, deadlines & routing stats
│   │   ├── Vessel.py                   # Ground vessel entity generating tasks
│   │   ├── Observer.py                 # Ground observer dome & summary reporting
│   │   ├── Ogm.py                      # Originator Message (OGM) model for BATMAN routing
│   │   └── packet.py                   # Network packet encapsulation
│   ├── core/
│   │   ├── simulation.py               # Task generation, admission control, offloading & SimPy loops
│   │   ├── ILP_simulation.py           # Integer Linear Programming (ILP) task assignment mode
│   │   ├── globals.py                  # Config resolution (env / CLI / defaults) & shared state
│   │   ├── experiments.py              # Experiment configuration utilities
│   │   └── enums.py                    # Simulation enumerations (e.g., AccPointMode)
│   ├── ilp/
│   │   └── sec_ilp_snapshot_v3.py      # Snapshot-based ILP optimization solver (PuLP/Gurobi/HiGHS)
│   ├── topology/
│   │   ├── topology.py                 # Dynamic topology snapshots & periodic updates
│   │   ├── user_based_topology.py      # Observer-centric visibility & dome filtering
│   │   ├── navis_orbit_manager.py      # Orbit prediction and sunset utilities
│   │   └── helpers/                    # Topology helper functions
│   ├── routing/
│   │   ├── routing_manager.py          # Network routing coordination (GREEDY, BATMAN, DSR, ROUND_ROBIN)
│   │   ├── multi_tier_round_robin.py   # Multi-tier (GEO > MEO > LEO) round-robin hop routing
│   │   ├── simulation_OGM.py           # OGM pre-computation routines
│   │   └── SaveCurrentSATOnFile.py     # TLE fetching and persistence
│   ├── federated_learning/             # FDRL modules (disabled by default on this branch)
│   │   ├── __init__.py
│   │   ├── actor_critic_model.py
│   │   ├── inference.py
│   │   ├── replay_buffer.py
│   │   └── trainer.py
│   └── utils/
│       └── utils.py                    # Timing and formatting helpers
├── config/
│   ├── config.json5                    # Active simulation, multi-orbit, routing & baseline parameters
│   ├── img_resolution.json5            # Active task mix probabilities and payload size distributions
│   ├── vessel_setting.json5            # Ground user settings
│   └── references/                     # Reference presets (def, 10x, 25x, 50x, 100x payload scales)
├── scripts/
│   ├── run_baseline.py                 # Evaluates the Layered Round-Robin baseline across multiple seeds
│   ├── evaluate_baseline.py            # Benchmarks BASELINE vs. FDRL, GREEDY, and ROUND_ROBIN
│   ├── analyze_decisions.py            # Offloading action & rejection breakdown by task service type
│   ├── compare_parameters.py           # Audits parameters_used_*.json across runs for consistency
│   ├── inspect_pkl.py                  # Experience buffer inspector
│   ├── collect_experiences.py          # FDRL experience collection utility
│   ├── train_fdrl_model.py             # Offline FDRL training utility
│   └── evaluate_fdrl.py                # FDRL evaluation script
├── final/                              # Cross-algorithm benchmark data & publication plots
│   ├── generate_plots.py               # Response time, p95 latency, energy & rolling metric plots
│   ├── generate_orbit_breakdown_plots.py
│   ├── generate_rolling_orbits.py
│   ├── generate_task_distribution_plots_by_orbit.py
│   ├── data/                           # Aggregated per-rate benchmark CSVs
│   ├── comparisons/                    # Multi-algorithm comparison figures
│   ├── orbit_breakdown/                # Per-orbit breakdown figures
│   └── plots/                          # Generated metric plots across payload & arrival scales
├── Plotters/
│   ├── plot_analysis_v2.py             # Simulation metric visualization and analysis
│   ├── orbital_plotters.py             # 3D/2D orbital trajectory plots
│   └── dome_plotter.py                 # Ground station coverage dome visualization
├── data/                               # Pre-computed topologies, TLEs & OGMs (git-ignored)
├── result/                             # Raw per-simulation CSVs and state snapshots (git-ignored)
├── results/                            # Baseline evaluation summaries, decision logs & params (git-ignored)
├── requirements.txt                    # Python dependencies (includes seaborn for final/ plots)
├── ruff.toml                           # Ruff linter/formatter settings
└── LICENSE                             # GNU GPLv3 License
```

---

## 📥 Requirements & Installation

Python 3.9+ is recommended. Install dependencies with:

```bash
pip install -r requirements.txt
```

---

## ⚙️ Configuration

Simulation behavior is controlled through JSON5 files in `config/`:

- **`config/config.json5`**:
  - **Baseline Switch**:
    ```json5
    {
      federated_learning: {
        enabled: false,
      },
      baseline_heuristic: {
        enabled: true,
      }
    }
    ```
  - **Workload & Queues**: `simulation_duration`, `arrival_time_exponential` (e.g., `0.1` = 10 req/s), `cpu_capacity_queue`, `net_capacity_queue`, `deadline`, `initial_energy`, `weight_energy`, `weight_response`.
  - **Multi-Orbit Constellation**: `use_static_meo_geo` (`true`), `num_MEO_satellites` (`9`), `num_GEO_satellites` (`3`), `MEO_altitude_km` (`20000`), `GEO_altitude_km` (`35786`), `deadline_multiplier_MEO` (`2.0`), `deadline_multiplier_GEO` (`3.0`), and `bandwidth_by_link_type`.
  - **Topology & Routing**: `Build_Configurations`, `Load_Configuration`, `redistribuite_OGM`, `AP_selection` (`"optimal"` or `"base"`), `SearchNode` (`"ERT"` or `"ILP"`), and `Routing_algorithm` (`GREEDY`, `ROUND_ROBIN`, `BATMAN`, `DSR`).
  - **Evaluation Seeds**: `federated_learning.evaluation_seeds` defines the default multi-seed evaluation set (e.g., `[600, 700, ..., 1500]`) used by `scripts/run_baseline.py` and `scripts/evaluate_baseline.py`.
- **`config/img_resolution.json5`**: Controls task class probabilities (`Generic_Service`, `CPU_Intensive`, `CPU_and_Data_Intensive`, `Batch`) and payload size ranges in MB.
- **`config/references/`**: Pre-configured pairs (`config_def.json5` through `config_100x.json5` and matching `img_resolution_*.json5`) for scaling payload sizes across experiments.

---

## 🏃 Running Simulations & Baseline Evaluation

### 1. Topology Pre-Computation (First-Time Setup Only)

If `data/configurations_AP_optimal.json` and `data/configurations_AP_base.json` (plus `data/OGMs_table.json` when using OGM routing) do not exist yet, generate them once by setting the following in `config/config.json5`:

| Parameter | First-Time Build | Normal Simulation | Description |
| :--- | :---: | :---: | :--- |
| `Build_Configurations` | `true` | `false` | Fetches TLEs, computes satellite trajectories/topologies, writes `data/configurations_AP_*.json`, and exits. |
| `redistribuite_OGM` | `true` / `false` | `true` | Pre-computes OGM routing tables (`data/OGMs_table.json`) during configuration build. |
| `Load_Configuration` | `false` | `true` | Loads pre-computed topology snapshots from `data/` for simulation runs. |

Run:

```bash
python -m src.main
```

Once `"File of configurations created"` is printed, restore `Build_Configurations: false` and `Load_Configuration: true` in `config/config.json5`.

### 2. Baseline Multi-Seed Evaluation Workflow

1. **Run the Layered Round-Robin Baseline**:
   Executes `BaselineHeuristic` across `evaluation_seeds` (or custom seeds) and writes summary metrics to `results/baseline_results_<timestamp>.csv`:
   ```bash
   python scripts/run_baseline.py
   # Run specific seeds or a single seed:
   python scripts/run_baseline.py --seeds 600 700 800
   python scripts/run_baseline.py --single 600
   ```

2. **Evaluate Baseline with Detailed Per-Task Logging**:
   Runs `BASELINE` (alone via `--baseline-only`, or alongside other algorithms) and exports both summary (`results/baseline_evaluation_<timestamp>.csv`) and per-task (`results/baseline_detailed_<timestamp>.csv`) logs:
   ```bash
   python scripts/evaluate_baseline.py --baseline-only
   python scripts/evaluate_baseline.py --baseline-only --seed 600
   ```

3. **Analyze Offloading Decisions & Audit Parameters**:
   ```bash
   # Inspect action distribution (CLIENT_LEO, FOG_MEO, CLOUD_GEO) & rejection reasons
   python scripts/analyze_decisions.py --file results/baseline_decisions_log_seed600.csv

   # Confirm identical environment configs across evaluated seeds/algorithms
   python scripts/compare_parameters.py results/parameters
   ```

4. **Generate Cross-Algorithm Comparison Plots (`final/`)**:
   ```bash
   cd final
   python generate_plots.py
   python generate_orbit_breakdown_plots.py
   python generate_rolling_orbits.py
   python generate_task_distribution_plots_by_orbit.py
   ```

### 3. Single Simulation Execution

To run a single simulation directly using `config/config.json5` (with `baseline_heuristic.enabled: true`):

```bash
python -m src.main
```

You can also override config paths via environment variables or positional arguments:

```bash
SIM_CONFIG=config/references/config_10x.json5 SIM_IMG=config/references/img_resolution_10x.json5 python -m src.main
```

---

## 📊 Outputs & Results

- **`results/`** *(Baseline evaluation & decision logs)*:
  - `baseline_results_<timestamp>.csv` / `baseline_evaluation_<timestamp>.csv`: Per-seed summary metrics (`task_completion_rate`, `avg_latency`, `p95_latency`, `avg_energy_per_success`, `total_tasks`).
  - `baseline_detailed_<timestamp>.csv`: Per-task records including task type, success flag, latency, energy, queue time, source satellite, and destination satellite.
  - `baseline_decisions_log_seed<seed>.csv`: Per-task chosen tier (`AP_LEO`, `CLIENT_LEO`, `FOG_MEO`, `CLOUD_GEO`), target satellite, `ACCEPTED`/`REJECTED` status, and rejection reason.
  - `parameters/parameters_used_BASELINE_seed<seed>_<timestamp>.json`: Exact configuration snapshot used for each run.
- **`result/`** *(Raw SimPy simulation outputs)*:
  - Structured by solver, access point count, deadline, energy budget, workload profile, seed, and routing algorithm (`results_*.csv`, `energy_stats_*.csv`, `used_config.json5`, `simulation_dataset.json`).
  - Visualizable with scripts in `Plotters/` (`plot_analysis_v2.py`, `orbital_plotters.py`, `dome_plotter.py`).
