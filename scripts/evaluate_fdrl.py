"""
Evaluate trained FDRL model against baseline heuristics.
"""

import os
import sys
import json
import csv
from datetime import datetime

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
    
    # Set the configuration for this run
    config = globals.config.copy()
    config["seed"] = seed
    
    # Configure routing algorithm
    if algo == "FDRL":
        config["federated_learning"] = {
            "enabled": True,
            "training_mode": False
        }
        # Enable FDRL but keep existing routing
        config["Routing_algorithm"]["GREEDY"] = True
    elif algo == "GREEDY":
        config["federated_learning"] = {"enabled": False}
        config["Routing_algorithm"] = {"BATMAN": False, "GREEDY": True, "DSR": False, "ROUND_ROBIN": False}
    elif algo == "ROUND_ROBIN":
        config["federated_learning"] = {"enabled": False}
        config["Routing_algorithm"] = {"BATMAN": False, "GREEDY": False, "DSR": False, "ROUND_ROBIN": True}
    
    globals.config = config
    
    # Reset global state to prevent index out of range and memory leaks across runs
    globals.config_index = 0
    globals.data_configurations = None
    if hasattr(globals, 'gbl_tasks'): globals.gbl_tasks = []
    if hasattr(globals, 'gbl_batch_completed'): globals.gbl_batch_completed = []
    
    # Force reload main to pick up state resets cleanly
    import importlib
    import src.main
    importlib.reload(src.main)
    from src.main import main
    
    try:
        main()
    except Exception as e:
        print(f"[EVAL] Simulation failed: {e}")
        import traceback
        traceback.print_exc()
        return None
    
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
    
    # Algorithms to compare
    algorithms = ["GREEDY", "ROUND_ROBIN", "FDRL"]
    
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