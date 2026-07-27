# SECMotionModel: Satellite Edge Computing Motion Simulation Model

SECMotionModel is a discrete-event simulation (DES) platform built on Python and [SimPy](https://simpy.readthedocs.io/), designed to model and analyze **Satellite Edge Computing (SEC)** in Low Earth Orbit (LEO) constellations. This project was developed as part of a BSc thesis to evaluate how satellite movement impacts coverage, latency, energy consumption, and task offloading efficiency.

## 🚀 Overview

As LEO satellite constellations (like Starlink) grow, the possibility of using satellites as "Edge Computing" nodes becomes viable. This project simulates the interaction stationary ground users (Vessels/Observers) and a dynamic constellation of satellites that provide both connectivity and computational resources.

## 📁 Project Structure

```
SECMotionModel/
├── src/
│   ├── main.py                 # Primary entry point for single simulation runs
│   ├── launcher.py             # Orchestrates batch simulation runs with multiprocessing
│   ├── classes/
│   │   ├── EdgeServer.py       # Satellite computational nodes with resource management
│   │   ├── Satellite.py        # Orbital mechanics using TLE data and Skyfield library
│   │   ├── Task.py             # Computational task definitions and properties
│   │   ├── Vessel.py           # Ground user entity that generates tasks
│   │   ├── Observer.py         # Alternative ground entity representation
│   │   ├── Ogm.py              # Orbit Graph Model for topology management
│   │   └── packet.py           # Network packet handling
│   ├── core/
│   │   ├── simulation.py       # Core simulation loops and task lifecycle
│   │   ├── globals.py          # Centralized configuration and state management
│   │   ├── experiments.py      # Experiment configuration and management
│   │   ├── enums.py            # Enumeration types for the simulation
│   │   └── ILP_simulation.py   # Integer Linear Programming based simulation
│   ├── topology/
│   │   ├── topology.py         # Dynamic network topology management
│   │   ├── user_based_topology.py  # User-centric topology handling
│   │   ├── navis_orbit_manager.py  # Orbit management utilities
│   │   └── helpers/            # Topology helper modules
│   ├── routing/
│   │   ├── routing_manager.py  # Routing algorithm coordination
│   │   ├── simulation_OGM.py   # OGM-based simulation routines
│   │   └── SaveCurrentSATOnFile.py  # Satellite state persistence
│   ├── federated_learning/     # Hierarchical FDRL for task offloading
│   │   ├── __init__.py         # Module initialization and exports
│   │   ├── dqn_model.py        # Deep Q-Network model
│   │   ├── inference.py        # FDRL inference engine
│   │   ├── replay_buffer.py    # Experience replay buffer
│   │   └── trainer.py          # Hierarchical training modules
│   ├── baseline_heuristic/     # Simple rule-based baseline for task offloading
│   │   ├── __init__.py         # Module initialization and exports
│   │   └── heuristic.py        # Rule-based heuristic implementation
│   └── utils/
│       └── utils.py            # Utility functions and helpers
├── config/
│   ├── config.json5           # Main simulation parameters
│   ├── img_resolution.json5   # Task generation parameters (computational complexity)
│   └── vessel_setting.json5    # Ground user specific settings
├── data/
│   ├── tle_data.txt           # Two-Line Element data for satellite orbits
│   ├── configurations_AP_optimal.json  # Pre-computed optimal configurations
│   └── configurations_AP_base.json    # Base configurations
├── plotters/
│   ├── plot_analysis_v2.py    # Advanced result visualization and analysis
│   ├── orbital_plotters.py     # Orbital trajectory visualization
│   └── dome_plotter.py         # Coverage dome visualization
├── result/                    # Simulation output directory
├── test/
│   └── testRouting_Multisimulation.py  # Multi-simulation routing tests
├── refactor/
│   └── compare_runs.py        # Run comparison utilities
├── scripts/                  # Utility and evaluation scripts
│   ├── collect_experiences.py # FDRL experience collection
│   ├── evaluate_fdrl.py      # FDRL model evaluation
│   └── train_fdrl_model.py   # FDRL model training
├── requirements.txt           # Python dependencies
├── LICENSE                    # Project license
└── ruff.toml                  # Code formatting configuration
```

---

## 🔧 Core Components

### Simulation Entry Points
- **`src/main.py`**: Initializes the SimPy environment and starts individual simulation processes
- **`src/launcher.py`**: Executes batch simulations in parallel across multiple configurations

### Domain Classes (`src/classes/`)
- **`EdgeServer.py`**: Implements satellites as computational nodes with CPU, Network, RAM, and Disk resource management, plus routing logic
- **`Satellite.py`**: Handles physical orbital mechanics using TLE data and the [Skyfield](https://rhodesmill.org/skyfield/) library
- **`Task.py`**: Defines computational tasks with their CPU demand, bandwidth requirements, data volume, and deadlines
- **`Vessel.py` / `Observer.py`**: Represent ground entities (users) that generate and offload tasks to the satellite network
- **`packet.py`**: Manages network packet transmission between nodes
- **`Ogm.py`**: Orbit Graph Model for representing dynamic network topology

### Core Simulation (`src/core/`)
- **`simulation.py`**: Contains the main simulation loops, task generation, scheduling, and result collection
- **`globals.py`**: Centralized configuration loading and global state management
- **`experiments.py`**: Experiment parameter management and configuration presets
- **`enums.py`**: Type definitions for simulation states and modes
- **`ILP_simulation.py`**: Integer Linear Programming optimization for resource allocation

### Network Topology (`src/topology/`)
- **`topology.py`**: Manages the dynamic network topology as satellites move in and out of range
- **`user_based_topology.py`**: User-centric approach to topology management
- **`navis_orbit_manager.py`**: Advanced orbit prediction and management utilities

### Routing (`src/routing/`)
- **`routing_manager.py`**: Coordinates routing algorithm selection and execution
- **`simulation_OGM.py`**: OGM-specific simulation routines
- **`SaveCurrentSATOnFile.py`**: Persists satellite state for analysis

### Federated Learning (`src/federated_learning/`)
- **`dqn_model.py`**: Deep Q-Network model for task offloading decisions with epsilon-greedy policy
- **`inference.py`**: FDRL inference engine that integrates with EdgeServer to provide offloading target selection
- **`replay_buffer.py`**: Experience replay buffer for storing (state, action, reward, next_state, done) tuples
- **`trainer.py`**: Hierarchical FDRL training modules implementing LEO trainers, MEO aggregators, and GEO aggregators

### Baseline Heuristic (`src/baseline_heuristic/`)
- **`heuristic.py`**: Simple rule-based heuristic for task offloading as a baseline for comparison. Implements static rules:
  - CPU_Intensive tasks → GEO satellites
  - CPU_and_Data_Intensive tasks → MEO satellites
  - Data intensive tasks (Generic_Service, Batch) → AP LEO or Client LEO
  - AP LEOs capped at 10% of overall workload

### FDRL Scripts (`scripts/`)
- **`collect_experiences.py`**: Run simulation with FDRL training enabled to collect experiences for model training
- **`evaluate_fdrl.py`**: Evaluate trained FDRL model against baseline heuristics (ROUND_ROBIN, GREEDY)
- **`train_fdrl_model.py`**: Offline hierarchical FDRL training using collected experiences

---


## ⚙️ Configuration

The simulation is highly customizable via JSON5 configuration files:
- **`config.json5`**: Main simulation parameters such as duration, satellite altitude, routing algorithms, energy models, and user locations.
- **`img_resolution.json5`**: Parameters for task generation (e.g., computational complexity of processing images/tasks).
- **`vessel_setting.json5`**: Specific settings for ground users.

### Baseline Configuration

To use the simple round robin instead of FDRL, add to your config:
```json5
{
  "baseline_heuristic": {
    "enabled": true
  }
}
```

The baseline heuristic is ROUND ROBIN.

---

## 📥 Requirements

Ensure you have Python 3.8+ installed. You can install the required dependencies using:

```bash
pip install -r requirements.txt
```

---
## 🏃 Run the SimulationFirst-Time 

SetupBefore running the simulation for the first time, you need to configure the config.json5 file. Ensure the following parameters are:

| Parameters | Value | Description | 
| :--- | :--- | :---|
| Build_Configurations| True | This enabled parameter will get all satellites and their movement in the firmament. |
| redistribuite_OGM | False | enabling this parameter we pre-build the redistribution of GMO packages|
| Routing_algorithm : BATMAN | False |
| Routing_algorithm : GREEDY | True |
| Routing_algorithm : DSR | False |

#### Execution

Once the configuration is set, launch the simulation by running:
```bash
python -m src.main
```

### Batch Runs
To run multiple simulations in parallel across different configurations (defined in the project structure):

```bash
python -m src.launcher
```

---

## 📊 Results and Analysis

Simulation results are typically saved in the `result/` directory as CSV files. These files contain detailed logs of:
- Task execution times and latencies.
- Energy consumption of the Edge Servers.
- Success/failure rates of task offloading based on deadlines.
- Coverage statistics for ground users.

You can use `plot_analysis_v2.py` or other scripts in the `plotters/` directory to visualize the data.
