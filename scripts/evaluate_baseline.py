"""
Evaluate baseline heuristic against other approaches (FDRL, GREEDY, ROUND_ROBIN).
"""

import argparse
import csv
import json
import os
import sys
from datetime import datetime

# Parse command line arguments BEFORE importing globals
parser = argparse.ArgumentParser(description="Evaluate baseline heuristic against other approaches")
parser.add_argument("--baseline-only", action="store_true", help="Only run baseline heuristic")
parser.add_argument("--seed", type=int, default=None, help="Single seed to run (overrides config evaluation_seeds)")
args = parser.parse_args()

# Remove our custom args from sys.argv so they don't interfere with other modules
sys.argv = [arg for arg in sys.argv if arg != "--baseline-only"]
if "--seed" in sys.argv:
    idx = sys.argv.index("--seed")
    sys.argv = sys.argv[:idx] + sys.argv[idx+2:]

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core import globals


def extract_metrics(metrics):
    """Extract metrics from simulation globals."""
    import numpy as np
    
    total_tasks = 0
    completed_tasks = 0
    total_latency = 0.0
    total_energy = 0.0
    latencies = []
    detailed_tasks = []
    
    for server in globals.edge_servers:
        if server:
            total_tasks += len(server.completed_tasks) + len(server.rejected_tasks)
            completed_tasks += len(server.completed_tasks)
            
            # Log successful tasks
            for task_data in server.completed_tasks:
                if len(task_data) >= 20:  
                    task_id = task_data[0]
                    task_type = task_data[1]
                    task_time = task_data[2]  # arrival_time_system
                    latency = task_data[6] if len(task_data) > 6 else 0  
                    queue_time = task_data[8] if len(task_data) > 8 else 0.0
                    orbit_dest = task_data[9] if len(task_data) > 9 else "Unknown"
                    energy = task_data[18] if len(task_data) > 18 else 0  
                    
                    total_latency += latency
                    total_energy += energy
                    latencies.append(latency)
                    detailed_tasks.append({
                        "task_id": task_id,
                        "task_type": task_type,
                        "time": task_time,
                        "success": 1,
                        "latency": latency,
                        "energy": energy,
                        "queue_time": queue_time,
                        "orbit_source": server.name,
                        "orbit_destination": orbit_dest
                    })
            
            # Log failed tasks
            for task_data in server.rejected_tasks:
                if len(task_data) >= 6:
                    task_id = task_data[0]
                    task_type = task_data[1]
                    task_time = task_data[2]  # arrival_time_system
                    detailed_tasks.append({
                        "task_id": task_id,
                        "task_type": task_type,
                        "time": task_time,
                        "success": 0,
                        "latency": 0.0,
                        "energy": 0.0,
                        "queue_time": 0.0,
                        "orbit_source": server.name,
                        "orbit_destination": "None"
                    })
    
    metrics["task_completion_rate"] = completed_tasks / total_tasks if total_tasks > 0 else 0
    metrics["avg_latency"] = total_latency / completed_tasks if completed_tasks > 0 else 0
    metrics["p95_latency"] = float(np.percentile(latencies, 95)) if latencies else 0.0
    metrics["avg_energy_per_success"] = total_energy / completed_tasks if completed_tasks > 0 else 0
    metrics["total_tasks"] = total_tasks
    metrics["detailed_tasks"] = detailed_tasks
    
    return metrics


def run_single_evaluation(algo, seed):
    """Run a single evaluation and return metrics."""
    print(f"\n[EVAL] Running {algo} with seed {seed}")
    
    # 1. Reset global state
    globals.config_index = 0
    if hasattr(globals, "gbl_tasks"): globals.gbl_tasks = []
    if hasattr(globals, "gbl_batch_completed"): globals.gbl_batch_completed = []
    
    from datetime import datetime
    
    import src.main
    import src.topology.topology
    
    original_load = src.topology.topology.loadConfiguration
    
    # 2. Intercept the configuration load
    def mock_load_configuration(env, data_configurations, OGMs_tables):
        # Apply overrides BEFORE calling original_load
        globals.config["seed"] = seed
        if "federated_learning" not in globals.config:
            globals.config["federated_learning"] = {}
        if "baseline_heuristic" not in globals.config:
            globals.config["baseline_heuristic"] = {}
        
        # Configure based on algorithm
        if algo == "BASELINE":
            globals.config["federated_learning"]["enabled"] = False
            globals.config["baseline_heuristic"]["enabled"] = True
            globals.config["Routing_algorithm"] = {"BATMAN": False, "GREEDY": True, "DSR": False, "ROUND_ROBIN": False}
        elif algo == "FDRL":
            globals.config["federated_learning"]["enabled"] = True
            globals.config["federated_learning"]["training_mode"] = False
            globals.config["baseline_heuristic"]["enabled"] = False
            globals.config["Routing_algorithm"] = {"BATMAN": False, "GREEDY": True, "DSR": False, "ROUND_ROBIN": False}
        elif algo == "GREEDY":
            globals.config["federated_learning"]["enabled"] = False
            globals.config["baseline_heuristic"]["enabled"] = False
            globals.config["Routing_algorithm"] = {"BATMAN": False, "GREEDY": True, "DSR": False, "ROUND_ROBIN": False}
        elif algo == "ROUND_ROBIN":
            globals.config["federated_learning"]["enabled"] = False
            globals.config["baseline_heuristic"]["enabled"] = False
            globals.config["Routing_algorithm"] = {"BATMAN": False, "GREEDY": False, "DSR": False, "ROUND_ROBIN": True}
        
        edge_servers, gap = original_load(env, data_configurations, OGMs_tables)
        
        # Save parameters used for this run
        params_output = {
            "algorithm": algo,
            "seed": seed,
            "config": globals.config.copy(),
            "timestamp": datetime.now().isoformat()
        }
        
        params_filename = f"results/parameters/parameters_used_{algo}_seed{seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        os.makedirs(os.path.dirname(params_filename), exist_ok=True)
        with open(params_filename, "w") as f:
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
        "p95_latency": 0.0,
        "avg_energy_per_success": 0.0,
        "total_tasks": 0
    })


def main():
    from src.core import globals
    
    fl_config = globals.config.get("federated_learning", {})
    evaluation_seeds = fl_config.get("evaluation_seeds", [])
    
    # Override seeds if single seed specified
    if args.seed is not None:
        evaluation_seeds = [args.seed]
    
    # Algorithms to compare
    algorithms = ["BASELINE"] if args.baseline_only else ["BASELINE", "FDRL", "GREEDY"]
    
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
    output_file = f"{output_dir}/baseline_evaluation_{timestamp}.csv"
    detailed_file = f"{output_dir}/baseline_detailed_{timestamp}.csv"
    os.makedirs(output_dir, exist_ok=True)
    
    detailed_results = []
    for r in results:
        algo = r["algorithm"]
        seed = r["seed"]
        # Pop detailed_tasks so it doesn't break the summary CSV writer
        for dt in r.pop("detailed_tasks", []):
            dt["algorithm"] = algo
            dt["seed"] = seed
            detailed_results.append(dt)
    
    with open(output_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["algorithm", "seed", "task_completion_rate", "avg_latency", "p95_latency", "avg_energy_per_success", "total_tasks"])
        writer.writeheader()
        writer.writerows(results)
        
    if detailed_results:
        with open(detailed_file, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "algorithm", "seed", "task_id", "task_type" ,"time", "success", 
                "latency", "energy", "queue_time", "orbit_source", "orbit_destination"
            ])
            writer.writeheader()
            writer.writerows(detailed_results)
    
    print(f"\n[EVAL] Results saved to {output_file}")
    print(f"[EVAL] Detailed task metrics saved to {detailed_file}")
    
    # Print summary
    print("\n[EVAL] Summary:")
    for algo in algorithms:
        algo_results = [r for r in results if r["algorithm"] == algo]
        if algo_results:
            avg_completion = sum(r["task_completion_rate"] for r in algo_results) / len(algo_results)
            avg_latency = sum(r.get("avg_latency", 0) for r in algo_results) / len(algo_results)
            avg_p95_latency = sum(r.get("p95_latency", 0) for r in algo_results) / len(algo_results)
            avg_energy = sum(r.get("avg_energy_per_success", 0) for r in algo_results) / len(algo_results)
            print(f"  {algo}: {avg_completion:.2%} completion, {avg_latency:.4f} avg lat, {avg_p95_latency:.4f} p95 lat, {avg_energy:.4f} energy/success")
        else:
            print(f"  {algo}: No results available")


if __name__ == "__main__":
    main()
