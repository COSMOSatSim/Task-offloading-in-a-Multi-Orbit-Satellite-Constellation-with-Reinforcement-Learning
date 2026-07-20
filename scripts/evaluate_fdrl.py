"""
Evaluate trained FDRL model against baseline heuristics.
"""

import argparse
import os
import sys
import json
import csv
import shutil
from pathlib import Path
from datetime import datetime

# Parse command line arguments BEFORE importing globals
parser = argparse.ArgumentParser(description="Evaluate FDRL against baseline heuristics")
parser.add_argument("--fdrl-only", action="store_true", help="Only run FDRL algorithm")
parser.add_argument("--seed", type=int, default=None, help="Single seed to run (overrides config evaluation_seeds)")
args = parser.parse_args()

# Remove our custom args from sys.argv so they don't interfere with other modules
# Filter out --fdrl-only flag
sys.argv = [arg for arg in sys.argv if arg != '--fdrl-only']
# Filter out --seed and its value if provided
if '--seed' in sys.argv:
    idx = sys.argv.index('--seed')
    # Remove both --seed and the value after it
    sys.argv = sys.argv[:idx] + sys.argv[idx+2:]

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core import globals


def run_evaluation_simulation(routing_algo, seed):
    """
    Run a simulation with specified routing algorithm and seed.
    Returns performance metrics.
    """
    config = globals.config.copy()
    
    # Set seed
    config["seed"] = seed
    
    # Configure routing
    config["Routing_algorithm"] = {
        "BATMAN": False,
        "GREEDY": (routing_algo == "GREEDY"),
        "DSR": False,
        "ROUND_ROBIN": (routing_algo == "ROUND_ROBIN")
    }
    
    # Enable FDRL for FDRL evaluation
    if routing_algo == "FDRL":
        config["federated_learning"] = {
            "enabled": True,
            "training_mode": False  # Pure exploitation
        }
    else:
        config["federated_learning"] = {
            "enabled": False
        }
    
    # Update globals
    globals.config = config
    
    # Run simulation
    from src.main import main
    
    # Capture metrics (implementation depends on your simulation)
    # This is a placeholder - you'll need to integrate with your metrics collection
    metrics = {
        "seed": seed,
        "algorithm": routing_algo,
        "task_completion_rate": 0.0,
        "avg_latency": 0.0,
        "avg_energy": 0.0,
        "total_tasks": 0
    }
    
    try:
        main()
        # After simulation, collect metrics from globals
        metrics = extract_metrics(metrics)
    except Exception as e:
        print(f"[EVAL] Simulation failed: {e}")
        import traceback
        traceback.print_exc()
    
    return metrics


def extract_metrics(metrics):
    """Extract metrics from simulation globals."""
    from src.core import globals
    
    # Example: Count completed tasks
    total_tasks = 0
    completed_tasks = 0
    total_latency = 0.0
    total_energy = 0.0
    
    for server in globals.edge_servers:
        if server:
            total_tasks += len(server.completed_tasks) + len(server.rejected_tasks)
            completed_tasks += len(server.completed_tasks)
            
            for task_data in server.completed_tasks:
                # Extract latency and energy from task data
                # This depends on your task completion recording format
                if len(task_data) >= 20:  # Make sure we have enough elements
                    # Assuming: [id, type, arr_sys, arr_q, start_t, end_t, ex_t, service_t, time_q, sel_srv, hops, qlen, transfer_t, image_size, DeadLine, exec_set, eps_cpu, eps_net, eps_tot, ...]
                    latency = task_data[6] if len(task_data) > 6 else 0  # execution time
                    energy = task_data[18] if len(task_data) > 18 else 0  # total energy
                    total_latency += latency
                    total_energy += energy
    
    metrics["task_completion_rate"] = completed_tasks / total_tasks if total_tasks > 0 else 0
    metrics["avg_latency"] = total_latency / completed_tasks if completed_tasks > 0 else 0
    metrics["avg_energy"] = total_energy / completed_tasks if completed_tasks > 0 else 0
    metrics["total_tasks"] = total_tasks
    
    return metrics


def run_single_evaluation(algo, seed):
    """Run a single evaluation and return metrics."""
    print(f"\n[EVAL] Running {algo} with seed {seed}")
    
    # 1. Reset global state
    from src.core import globals
    globals.config_index = 0
    if hasattr(globals, 'gbl_tasks'): globals.gbl_tasks = []
    if hasattr(globals, 'gbl_batch_completed'): globals.gbl_batch_completed = []
    
    import src.main
    import src.topology.topology
    import json
    import os
    from datetime import datetime
    
    original_load = src.topology.topology.loadConfiguration

    # 2. Intercept the configuration load
    def mock_load_configuration(env, data_configurations, OGMs_tables):
        edge_servers, gap = original_load(env, data_configurations, OGMs_tables)
        
        # Apply overrides safely without wiping out 'model_path' and other settings
        globals.config["seed"] = seed
        if algo == "FDRL":
            globals.config["federated_learning"]["enabled"] = True
            globals.config["federated_learning"]["training_mode"] = False
            globals.config["Routing_algorithm"] = {"BATMAN": False, "GREEDY": True, "DSR": False, "ROUND_ROBIN": False}
        elif algo == "GREEDY":
            globals.config["federated_learning"]["enabled"] = False
            globals.config["Routing_algorithm"] = {"BATMAN": False, "GREEDY": True, "DSR": False, "ROUND_ROBIN": False}
        elif algo == "ROUND_ROBIN":
            globals.config["federated_learning"]["enabled"] = False
            globals.config["Routing_algorithm"] = {"BATMAN": False, "GREEDY": False, "DSR": False, "ROUND_ROBIN": True}
            
        # Save parameters used for this run
        params_output = {
            "algorithm": algo,
            "seed": seed,
            "config": globals.config.copy(),
            "timestamp": datetime.now().isoformat()
        }
        
        params_filename = f"results/parameters/parameters_used_{algo}_seed{seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(params_filename, 'w') as f:
            json.dump(params_output, f, indent=4)
        print(f"[EVAL] Parameters written to {params_filename}")
            
        return edge_servers, gap
        
    # 3. Patch and run
    src.main.loadConfiguration = mock_load_configuration
    
    try:
        src.main.main()
    except Exception as e:
        print(f"[EVAL] Simulation failed: {e}")
        import traceback
        traceback.print_exc()
        return None
    finally:
        src.main.loadConfiguration = original_load
        
    # Extract metrics
    return extract_metrics({
        "seed": seed,
        "algorithm": algo,
        "task_completion_rate": 0.0,
        "avg_latency": 0.0,
        "avg_energy": 0.0,
        "total_tasks": 0
    })

def main():
    from src.core import globals
    
    fl_config = globals.config.get("federated_learning", {})
    evaluation_seeds = fl_config.get("evaluation_seeds", [99, 199, 299])
    
    # Override seeds if single seed specified
    if args.seed is not None:
        evaluation_seeds = [args.seed]
    
    # Algorithms to compare
    algorithms = ["FDRL"] if args.fdrl_only else ["ROUND_ROBIN", "FDRL"]
    
    # Run evaluations
    results = []
    for algo in algorithms:
        for seed in evaluation_seeds:
            print(f"\n[EVAL] Running {algo} with seed {seed}")
            metrics = run_single_evaluation(algo, seed)
            if metrics:
                results.append(metrics)
                print(f"[EVAL] {algo} seed={seed}: completion={metrics.get('task_completion_rate', 0):.2%}")
            else:
                print(f"[EVAL] {algo} seed={seed}: FAILED")
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = "results"
    output_file = f"{output_dir}/fdrl_evaluation_{timestamp}.csv"
    os.makedirs(output_dir, exist_ok=True)
    
    with open(output_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["algorithm", "seed", "task_completion_rate", "avg_latency", "avg_energy", "total_tasks"])
        writer.writeheader()
        writer.writerows(results)
    
    print(f"\n[EVAL] Results saved to {output_file}")
    
    # Print summary
    print("\n[EVAL] Summary:")
    for algo in algorithms:
        algo_results = [r for r in results if r["algorithm"] == algo]
        if algo_results:
            avg_completion = sum(r["task_completion_rate"] for r in algo_results) / len(algo_results)
            avg_latency = sum(r.get("avg_latency", 0) for r in algo_results) / len(algo_results)
            avg_energy = sum(r.get("avg_energy", 0) for r in algo_results) / len(algo_results)
            print(f"  {algo}: {avg_completion:.2%} avg completion, {avg_latency:.4f} avg latency, {avg_energy:.4f} avg energy")
        else:
            print(f"  {algo}: No results available")


if __name__ == "__main__":
    main()