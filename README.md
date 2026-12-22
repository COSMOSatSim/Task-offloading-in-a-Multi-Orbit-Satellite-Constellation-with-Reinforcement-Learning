# SECMotionModel: Multi-Orbit Satellite Edge Computing Simulation (DQN Branch)

SECMotionModel is a discrete-event simulation (DES) platform built with Python and [SimPy](https://simpy.readthedocs.io/) to model **Multi-Orbit Satellite Edge Computing (SEC)** across **Low Earth Orbit (LEO)**, **Medium Earth Orbit (MEO)**, and **Geostationary Orbit (GEO)** tiers.

This repository maintains two primary branches:
- **`DQN` (this branch)**: Hierarchical **Federated Deep Reinforcement Learning (FDRL)** task offloader using a Deep Q-Network (`DQNModel`) to dynamically dispatch tasks across `AP_LEO`, `CLIENT_LEO`, `FOG_MEO`, and `CLOUD_GEO` nodes.
- **`heuristics-baseline`**: Layered **Round-Robin** multi-orbit offloading baseline (`BaselineHeuristic`) and cross-algorithm plotting utilities.

---

## 🚀 Overview

Ground users (Observers/Vessels) generate heterogeneous computational tasks under dynamic satellite visibility windows. The simulator separates **application-layer task offloading** (*where* a task is executed) from **network-layer inter-satellite link (ISL) routing** (*how* packets reach the chosen target):

- **LEO Tier (Dynamic, TLE-driven)**: Simulated using real Two-Line Element (TLE) orbital mechanics via [Skyfield](https://rhodesmill.org/skyfield/). Only LEO satellites inside the ground coverage dome can act as **Access Points (`AP_LEO`)** receiving tasks directly from ground users; nearby LEO satellites serve as **`CLIENT_LEO`** offloading targets (`1.0x` baseline CPU capacity, 659 km default laser ISL range).
- **MEO Tier (`FOG_MEO`, Static Walker Delta)**: 9 static satellites at 20,000 km arranged in 3 equatorial planes (3 satellites/plane), offering `1.35x` CPU capacity and a `2.0x` deadline multiplier.
- **GEO Tier (`CLOUD_GEO`, Static Geostationary)**: 3 static equatorial satellites at 35,786 km spaced 120° apart (anchored over the simulation location, e.g., Rome), offering `1.50x` CPU capacity and a `3.0x` deadline multiplier.
- **Tier-Aware Links**: Maximum communication range and link bandwidth scale automatically by link pair (`LEO_LEO`, `LEO_MEO`, `LEO_GEO`, `MEO_MEO`, `MEO_GEO`, `GEO_GEO`).

---

## 🧠 Hierarchical Federated DQN Architecture

When a task arrives at an `AP_LEO` satellite, the FDRL engine extracts a **23-dimensional normalized state vector**:
- **Task features (10)**: 4-way task-type one-hot (`CPU_Intensive`, `CPU_and_Data_Intensive`, `Generic_Service`, `Batch`), payload size (`image_size`), CPU demand (`d_cpu`), network demand (`d_net`), deadline, required RAM, and required disk.
- **Server features (8)**: 3-way orbital-tier one-hot (`LEO`, `MEO`, `GEO`), remaining battery ratio, CPU & network queue lengths, and CPU & network utilization ratios.
- **Network features (5)**: Neighbor count, mean neighbor latency, mean neighbor bandwidth, elevation angle, and normalized simulation timestamp.

The `DQNModel` (`23 -> 256 -> 256 -> 4` with ReLU activations) outputs Q-values over **4 offloading actions**:
| Action Index | Action Label | Target Selection |
| :---: | :--- | :--- |
| `0` | `AP_LEO` | Execute locally on the receiving Access Point LEO satellite |
| `1` | `CLIENT_LEO` | Offload to the lowest-latency neighboring LEO satellite |
| `2` | `FOG_MEO` | Offload to the lowest-latency reachable MEO satellite |
| `3` | `CLOUD_GEO` | Offload to the lowest-latency reachable GEO satellite |

- **Reward Formulation**: Negative weighted combination of expected total completion time (processing + ISL transmission + local/remote queue wait) and total energy (CPU execution + ISL transmission) governed by `weight_response` (`0.3`) and `weight_energy` (`0.7`), with hard `-10.0` penalties for deadline violations, unreachable targets, or local CPU queue saturation.
- **3-Tier Federated Training (`LEO -> MEO -> GEO`)**:
  1. **`LEOTrainer`**: Trains local DQNs on per-satellite experience replay buffers using Huber loss (`SmoothL1Loss`), Adam, gradient clipping, and periodic target-network syncs.
  2. **`MEOAggregator`**: Performs cluster-level aggregation (`fedavg`, `weighted`, or `equal`) across assigned LEO trainers.
  3. **`GEOAggregator` & `FDRLOrchestrator`**: Aggregates MEO models into a global model (`models/dqn_global.pth`) and broadcasts global weights back down `GEO -> MEO -> LEO` with early stopping (`patience_limit`).

---

## 📁 Project Structure

```text
SECMotionModel/
├── src/
│   ├── main.py                         # Primary entry point for single simulation runs
│   ├── launcher.py                     # Legacy multiprocessing runner for SIMS_SETS/ configs
│   ├── classes/
│   │   ├── EdgeServer.py               # Satellite compute/network queues, energy model & FDRL hooks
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
│   ├── federated_learning/
│   │   ├── __init__.py                 # Package exports
│   │   ├── dqn_model.py                # Feedforward Deep Q-Network & epsilon-greedy policy
│   │   ├── inference.py                # 23-feature extraction, action-to-server mapping & reward logic
│   │   ├── replay_buffer.py            # Experience replay buffer
│   │   └── trainer.py                  # LEOTrainer, MEOAggregator, GEOAggregator & FDRLOrchestrator
│   └── utils/
│       └── utils.py                    # Timing and formatting helpers
├── config/
│   ├── config.json5                    # Active simulation, multi-orbit, routing & FDRL parameters
│   ├── img_resolution.json5            # Active task mix probabilities and payload size distributions
│   ├── vessel_setting.json5            # Ground user settings
│   └── references/                     # Reference presets (def, 10x, 25x, 50x, 100x payload scales)
├── scripts/
│   ├── collect_experiences.py          # Multi-seed simulation runner to collect LEO replay buffers
│   ├── train_fdrl_model.py             # Offline hierarchical LEO->MEO->GEO DQN training
│   ├── evaluate_fdrl.py                # Benchmark trained FDRL model vs. ROUND_ROBIN / GREEDY
│   ├── run_batch_all.py                # Batch evaluator across directories of saved dqn_global.pth models
│   ├── analyze_decisions.py            # Offloading action & rejection breakdown by task service type
│   ├── inspect_pkl.py                  # Action distribution & reward inspector for .pkl experience files
│   └── compare_parameters.py           # Audits parameters_used_*.json across runs for consistency
├── Plotters/
│   ├── plot_analysis_v2.py             # Simulation metric visualization and analysis
│   ├── orbital_plotters.py             # 3D/2D orbital trajectory plots
│   └── dome_plotter.py                 # Ground station coverage dome visualization
├── data/                               # Pre-computed topologies, TLEs, OGMs & experience buffers (git-ignored)
├── models/                             # Trained global PyTorch weights, e.g. dqn_global.pth (git-ignored)
├── result/                             # Raw per-simulation CSVs and state snapshots (git-ignored)
├── results/                            # FDRL evaluation summaries, detailed logs & run params (git-ignored)
├── requirements.txt                    # Python dependencies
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
  - **Workload & Queues**: `simulation_duration`, `arrival_time_exponential` (e.g., `0.1` = 10 req/s), `cpu_capacity_queue`, `net_capacity_queue`, `deadline`, `initial_energy`, `weight_energy`, `weight_response`.
  - **Multi-Orbit Constellation**: `use_static_meo_geo` (`true`), `num_MEO_satellites` (`9`), `num_GEO_satellites` (`3`), `MEO_altitude_km` (`20000`), `GEO_altitude_km` (`35786`), `deadline_multiplier_MEO` (`2.0`), `deadline_multiplier_GEO` (`3.0`), and `bandwidth_by_link_type`.
  - **Topology & Routing**: `Build_Configurations`, `Load_Configuration`, `redistribuite_OGM`, `AP_selection` (`"optimal"` or `"base"`), `SearchNode` (`"ERT"` or `"ILP"`), and `Routing_algorithm` (`GREEDY`, `ROUND_ROBIN`, `BATMAN`, `DSR`).
  - **FDRL (`federated_learning`)**: `enabled`, `training_mode`, `model_path` (`"models/dqn_global.pth"`), `input_size` (`23`), `hidden_size` (`256`), `output_size` (`4`), `learning_rate`, `gamma`, `batch_size`, `epsilon_start`/`epsilon_min`/`epsilon_decay`, `target_update_freq`, `local_training_steps`, `num_training_rounds`, `patience_limit`, `training_seed_range`, and `evaluation_seeds`.
- **`config/img_resolution.json5`**: Controls task class probabilities (`Generic_Service`, `CPU_Intensive`, `CPU_and_Data_Intensive`, `Batch`) and payload size ranges in MB.
- **`config/references/`**: Pre-configured pairs (`config_def.json5` through `config_100x.json5` and matching `img_resolution_*.json5`) for scaling payload sizes across experiments.

---

## 🏃 Running Simulations & FDRL Workflow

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

### 2. End-to-End DQN Training & Evaluation Pipeline

1. **Collect Training Experiences**:
   Runs simulations across `federated_learning.training_seed_range` with exploration enabled and saves global and per-LEO experience buffers (`data/fdrl_experiences/leo_experiences.pkl`):
   ```bash
   python scripts/collect_experiences.py
   ```

2. **Inspect Collected Replay Buffers (Optional)**:
   View total experiences, action distribution (`AP_LEO`, `CLIENT_LEO`, `FOG_MEO`, `CLOUD_GEO`), and per-action reward statistics:
   ```bash
   python scripts/inspect_pkl.py data/fdrl_experiences/leo_experiences.pkl
   ```

3. **Train the Hierarchical Federated DQN Offline**:
   Distributes localized LEO experiences across the `LEO -> MEO -> GEO` hierarchy, runs federated training rounds with early stopping, and saves global weights to `models/dqn_global.pth`:
   ```bash
   python scripts/train_fdrl_model.py
   ```

4. **Evaluate Trained Model**:
   Evaluates the trained DQN (`training_mode: false`, greedy Q-value exploitation) across `federated_learning.evaluation_seeds` against `ROUND_ROBIN` (or standalone with `--fdrl-only`):
   ```bash
   python scripts/evaluate_fdrl.py
   # Run FDRL only or test a single seed:
   python scripts/evaluate_fdrl.py --fdrl-only
   python scripts/evaluate_fdrl.py --seed 600
   ```

5. **Analyze Offloading Decisions & Verify Parameters**:
   ```bash
   # Aggregate action selection by service type & failure reasons across evaluation seeds
   python scripts/analyze_decisions.py --type fdrl --aggregate

   # Verify all compared runs used identical environment parameters
   python scripts/compare_parameters.py results/parameters
   ```

### 3. Single Simulation Execution

To run a single simulation directly with the current `config/config.json5` (ensure `federated_learning.training_mode` is `false` if running inference with `models/dqn_global.pth`):

```bash
python -m src.main
```

You can also override config paths via environment variables or positional arguments:

```bash
SIM_CONFIG=config/references/config_10x.json5 SIM_IMG=config/references/img_resolution_10x.json5 python -m src.main
```

---

## 📊 Outputs & Results

- **`results/`** *(FDRL evaluation & decision analysis)*:
  - `fdrl_evaluation_<timestamp>.csv`: Per-seed summary metrics (`task_completion_rate`, `avg_latency`, `p95_latency`, `avg_energy`, `total_tasks`).
  - `fdrl_detailed_<timestamp>.csv`: Per-task execution records including task type, success flag, latency, energy, queue wait, source satellite, and destination satellite.
  - `fdrl_decisions_log_seed<seed>.csv`: Per-task offloading action (`AP_LEO`, `CLIENT_LEO`, `FOG_MEO`, `CLOUD_GEO`), target server, `ACCEPTED`/`REJECTED` status, and rejection reason.
  - `parameters/parameters_used_<algo>_seed<seed>_<timestamp>.json`: Exact configuration snapshot used for each evaluation run.
- **`result/`** *(Raw SimPy simulation outputs)*:
  - Structured by solver, access point count, deadline, energy budget, workload profile, seed, and routing algorithm (`results_*.csv`, `energy_stats_*.csv`, `used_config.json5`, `simulation_dataset.json`).
  - Visualizable with scripts in `Plotters/` (`plot_analysis_v2.py`, `orbital_plotters.py`, `dome_plotter.py`).
