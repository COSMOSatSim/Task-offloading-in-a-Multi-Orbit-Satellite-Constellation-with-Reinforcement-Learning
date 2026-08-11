"""
Run simulation with FDRL training enabled to collect experiences.
This script runs multiple simulations with different seeds to build
a diverse training dataset.
"""

import os
import pickle
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core import globals


def setup_fdrl_collection(server_map, config):
    """Initialize FDRL data collection."""
    from src.federated_learning.replay_buffer import ReplayBuffer
    fl_config = config.get("federated_learning", {})
    # Check if buffer already exists to allow accumulation across seeds
    if not hasattr(globals, "fdrl_experience_buffer"):
        globals.fdrl_experience_buffer = ReplayBuffer(
            capacity = fl_config.get("experience_collection_buffer_capacity", 100000)
        )
        globals.fdrl_leo_experiences = {}
        print("[FDRL] Experience collection initialized")
    else:
        print("[FDRL] Experience buffer retained from previous run")


def save_fdrl_experiences(config):
    """Save collected experiences to file."""
    if not hasattr(globals, "fdrl_experience_buffer"):
        print("[FDRL] No experience buffer found")
        return
    
    fl_config = config.get("federated_learning", {})
    data_dir = fl_config.get("data_dir", "data/fdrl_experiences")
    filename = "experiences.pkl"

    os.makedirs(data_dir, exist_ok=True)
    filepath = os.path.join(data_dir, filename)
    
    globals.fdrl_experience_buffer.save(filepath)
    print(f"[FDRL] Saved {len(globals.fdrl_experience_buffer)} experiences to {filepath}")
    
    # Also save per-LEO experiences if available
    if hasattr(globals, "fdrl_leo_experiences"):
        leo_filepath = os.path.join(data_dir, "leo_experiences.pkl")
        with open(leo_filepath, "wb") as f:
            pickle.dump(globals.fdrl_leo_experiences, f)
        print(f"[FDRL] Saved LEO-specific experiences to {leo_filepath}")


def run_training_simulation(seed):
    """Run a single training simulation with the given seed."""
    from src.core import globals

    # Save original state
    original_config = globals.config.copy()
    original_data_configs = getattr(globals, "data_configurations", None)
    original_config_index = getattr(globals, "config_index", 0)

    try:
        config = globals.config
        fl_config = config.get("federated_learning", {})

        print(f"\n[FDRL] Running training simulation with seed {seed}")

        # Update config BEFORE importing main
        config["seed"] = seed
        config["federated_learning"]["training_mode"] = True
        config["federated_learning"]["enabled"] = True
        config["federated_learning"]["save_experiences"] = True

        # Reset topology-related global state
        globals.data_configurations = None  # Reset to force reload
        globals.config_index = 0  # Reset index

        # Import main AFTER setting config (this ensures FDRL setup sees training_mode=True)
        import importlib

        import src.main
        importlib.reload(src.main)  # Force reload to pick up config changes
        from src.main import main

        main()

        # Save experiences after this simulation
        save_fdrl_experiences(config)

    except Exception as e:
        print(f"[FDRL] Simulation with seed {seed} failed: {e}")
        import traceback
        traceback.print_exc()
        raise
    finally:
        # Restore original state
        globals.config = original_config
        globals.data_configurations = original_data_configs
        globals.config_index = original_config_index

def run_training_simulations():
    """Run multiple training simulations with different seeds."""
    config = globals.config
    fl_config = config.get("federated_learning", {})
    
    # Get seed range and generate seeds
    seed_range = fl_config.get("training_seed_range", [1, 500])
    if isinstance(seed_range, list) and len(seed_range) == 2:
        seeds = list(range(seed_range[0], seed_range[1] + 1))
    else:
        # Fallback to old training_seeds format for backward compatibility
        seeds = fl_config.get("training_seeds", list(range(1, 501)))
    
    total_experiences = 0
    
    for seed in seeds:
        print(f"\n{'='*60}")
        print(f"[FDRL] Starting training simulation {seeds.index(seed) + 1}/{len(seeds)} with seed {seed}")
        print(f"{'='*60}")
        
        try:
            run_training_simulation(seed)
            
            # Update total experience count accurately
            if hasattr(globals, "fdrl_experience_buffer"):
                total_experiences = len(globals.fdrl_experience_buffer)
                print(f"[FDRL] Current buffer size: {total_experiences} experiences")
        except Exception as e:
            print(f"[FDRL] Error in simulation with seed {seed}: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n[FDRL] Training data collection complete. Total experiences: {total_experiences}")


def collect_single_simulation():
    """Run a single simulation for experience collection."""
    config = globals.config
    fl_config = config.get("federated_learning", {})
    
    # Set up FDRL collection
    setup_fdrl_collection(globals.edge_servers_dict if hasattr(globals, "edge_servers_dict") else {}, config)
    
    # Update config
    config["federated_learning"]["training_mode"] = True
    config["federated_learning"]["enabled"] = True
    
    # Import and run simulation
    from src.main import main
    
    try:
        main()
    except Exception as e:
        print(f"[FDRL] Simulation failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Save experiences
    save_fdrl_experiences(config)


if __name__ == "__main__":
    # Load config
    from src.core import globals
    
    # Initialize server map if not exists
    if not hasattr(globals, "edge_servers_dict"):
        globals.edge_servers_dict = {}
    
    # Check if we should run multiple simulations or just one
    import argparse
    parser = argparse.ArgumentParser(description="Collect FDRL training experiences")
    parser.add_argument("--single", action="store_true", help="Run single simulation instead of multiple seeds")
    args = parser.parse_args()
    
    if args.single:
        collect_single_simulation()
    else:
        run_training_simulations()