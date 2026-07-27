"""
Run baseline heuristic over multiple seeds from config.
Simple script to evaluate baseline heuristic performance.
"""

import argparse
import csv
import json
import os
import sys
from datetime import datetime

# Parse command line arguments
parser = argparse.ArgumentParser(description="Run baseline heuristic over multiple seeds")
parser.add_argument("--seeds", nargs="+", type=int, default=None, 
                    help="Specific seeds to run (overrides config evaluation_seeds)")
parser.add_argument("--single", type=int, default=None,
                    help="Run a single seed (convenience)")
args = parser.parse_args()

# Remove our custom args from sys.argv
sys.argv = [arg for arg in sys.argv if "--seeds" not in arg and "--single" not in arg]
# Remove seed values
for i, arg in enumerate(sys.argv[:]):
    try:
        int(arg)
        sys.argv.remove(arg)
    except ValueError:
        pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core import globals


def extract_metrics():
    """Extract metrics from simulation globals."""
    import numpy as np
    
    total_tasks = 0
    completed_tasks = 0
    total_latency = 0.0
    total_energy = 0.0
    latencies = []
    
    for server in globals.edge_servers:
        if server:
            total_tasks += len(server.completed_tasks) + len(server.rejected_tasks)
            completed_tasks += len(server.completed_tasks)
            
            for task_data in server.completed_tasks:
                if len(task_data) >= 20:  
                    latency = task_data[6] if len(task_data) > 6 else 0  
                    energy = task_data[18] if len(task_data) > 18 else 0  
                    total_latency += latency
                    total_energy += energy
                    latencies.append(latency)
    
    return {
        "task_completion_rate": completed_tasks / total_tasks if total_tasks > 0 else 0,
        "avg_latency": total_latency / completed_tasks if completed_tasks > 0 else 0,
        "p95_latency": float(np.percentile(latencies, 95)) if latencies else 0.0,
        "avg_energy_per_success": total_energy / completed_tasks if completed_tasks > 0 else 0,
        "total_tasks": total_tasks
    }


def run_baseline_seed(seed):
    """Run baseline heuristic with a specific seed."""
    print(f"\n[BASELINE] Running with seed {seed}")
    
    # Reset global state
    globals.config_index = 0
    if hasattr(globals, "gbl_tasks"): globals.gbl_tasks = []
    if hasattr(globals, "gbl_batch_completed"): globals.gbl_batch_completed = []
    
    import src.main
    import src.topology.topology
    
    original_load = src.topology.topology.loadConfiguration
    
    # Intercept configuration load to set baseline heuristic
    def mock_load_configuration(env, data_configurations, OGMs_tables):
        globals.config["seed"] = seed
        
        # Ensure configs exist
        if "federated_learning" not in globals.config:
            globals.config["federated_learning"] = {}
        if "baseline_heuristic" not in globals.config:
            globals.config["baseline_heuristic"] = {}
        
        # Enable baseline heuristic, disable FDRL
        globals.config["federated_learning"]["enabled"] = False
        globals.config["baseline_heuristic"]["enabled"] = True
        globals.config["Routing_algorithm"] = {
            "BATMAN": False,
            "GREEDY": True,
            "DSR": False,
            "ROUND_ROBIN": False
        }
        
        edge_servers, gap = original_load(env, data_configurations, OGMs_tables)
        
        # Save parameters used for this run
        params_output = {
            "algorithm": "BASELINE",
            "seed": seed,
            "config": globals.config.copy(),
            "timestamp": datetime.now().isoformat()
        }
        
        params_dir = "results/parameters"
        os.makedirs(params_dir, exist_ok=True)
        params_filename = f"{params_dir}/parameters_used_BASELINE_seed{seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(params_filename, "w") as f:
            json.dump(params_output, f, indent=4)
        print(f"[BASELINE] Parameters written to {params_filename}")
        
        return edge_servers, gap
    
    # Patch and run
    src.main.loadConfiguration = mock_load_configuration
    
    try:
        src.main.main()
        metrics = extract_metrics()
        print(f"[BASELINE] Seed {seed}: completion={metrics['task_completion_rate']:.2%}")
        return metrics
    except Exception as e:
        print(f"[BASELINE] Seed {seed} FAILED: {e}")
        import traceback
        traceback.print_exc()
        return None
    finally:
        src.main.loadConfiguration = original_load


def main():
    # Get seeds to run
    seeds = []
    
    if args.single is not None:
        seeds = [args.single]
    elif args.seeds is not None:
        seeds = args.seeds
    else:
        # Use evaluation_seeds from config
        fl_config = globals.config.get("federated_learning", {})
        seeds = fl_config.get("evaluation_seeds", [])
    
    print(f"[BASELINE] Will run on {len(seeds)} seeds: {seeds}")
    
    # Run on all seeds
    results = []
    for seed in seeds:
        metrics = run_baseline_seed(seed)
        if metrics:
            results.append({
                "algorithm": "BASELINE",
                "seed": seed,
                **metrics
            })
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = "results"
    output_file = f"{output_dir}/baseline_results_{timestamp}.csv"
    os.makedirs(output_dir, exist_ok=True)
    
    with open(output_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "algorithm", "seed", "task_completion_rate", 
            "avg_latency", "p95_latency", "avg_energy_per_success", "total_tasks"
        ])
        writer.writeheader()
        writer.writerows(results)
    
    print(f"\n[BASELINE] Results saved to {output_file}")
    
    # Print summary
    if results:
        completion_rates = [r["task_completion_rate"] for r in results]
        avg_latencies = [r["avg_latency"] for r in results]
        p95_latencies = [r["p95_latency"] for r in results]
        avg_energies = [r["avg_energy_per_success"] for r in results]
        
        print("\n[BASELINE] Summary:")
        print(f"  Average completion rate: {sum(completion_rates)/len(completion_rates):.2%}")
        print(f"  Average latency: {sum(avg_latencies)/len(avg_latencies):.4f}")
        print(f"  Average p95 latency: {sum(p95_latencies)/len(p95_latencies):.4f}")
        print(f"  Average energy per success: {sum(avg_energies)/len(avg_energies):.4f}")
    else:
        print("\n[BASELINE] No results available")


if __name__ == "__main__":
    main()
