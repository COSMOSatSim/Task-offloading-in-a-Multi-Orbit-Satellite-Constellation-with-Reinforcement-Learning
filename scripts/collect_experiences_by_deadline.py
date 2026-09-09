"""
Run collect_experiences for multiple deadline values.
Saves experiences.pkl and leo_experiences.pkl in a folder for each deadline.
Recovers gracefully if a run crashes by deleting the files and retrying.

Usage:
    python scripts/collect_experiences_by_deadline.py [--dry-run]
"""

import os
import sys
import time
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Parse CLI arguments BEFORE importing globals
parser = argparse.ArgumentParser(description="Collect FDRL experiences for multiple deadlines")
parser.add_argument("--dry-run", action="store_true", help="Test mode: print deadlines and directories without running")
args, _ = parser.parse_known_args()

# Remove --dry-run from sys.argv so it doesn't confuse the config loader
if args.dry_run:
    sys.argv = [sys.argv[0]]

from src.core import globals


DEADLINES = [0.5, 0.25, 0.16, 0.125, 0.1]
MAX_RETRIES = 3


def get_deadline_folder(deadline):
    return f"data/fdrl_experiences_by_deadline/deadline_{deadline}"


def cleanup_deadline_files(deadline):
    folder = get_deadline_folder(deadline)
    if os.path.exists(folder):
        for filename in ["experiences.pkl", "leo_experiences.pkl"]:
            filepath = os.path.join(folder, filename)
            if os.path.exists(filepath):
                os.remove(filepath)
                print(f"[CLEANUP] Deleted {filepath}")


def verify_files(deadline):
    folder = get_deadline_folder(deadline)
    exp_path = os.path.join(folder, "experiences.pkl")
    leo_path = os.path.join(folder, "leo_experiences.pkl")
    
    if not os.path.exists(exp_path) or not os.path.exists(leo_path):
        return False
    
    exp_size = os.path.getsize(exp_path)
    leo_size = os.path.getsize(leo_path)
    
    if exp_size == 0 or leo_size == 0:
        return False
    
    print(f"  Verified: experiences.pkl ({exp_size} bytes), leo_experiences.pkl ({leo_size} bytes)")
    return True


def reset_fdrl_state():
    """Reset FDRL-related global state."""
    if hasattr(globals, "fdrl_experience_buffer"):
        delattr(globals, "fdrl_experience_buffer")
    if hasattr(globals, "fdrl_leo_experiences"):
        delattr(globals, "fdrl_leo_experiences")
    if hasattr(globals, "edge_servers_dict"):
        delattr(globals, "edge_servers_dict")
    globals.edge_servers_dict = {}
    globals.data_configurations = None
    globals.config_index = 0


def setup_fdrl_collection(config):
    """Initialize FDRL data collection."""
    from src.federated_learning.replay_buffer import ReplayBuffer
    fl_config = config.get("federated_learning", {})
    
    if not hasattr(globals, "fdrl_experience_buffer"):
        globals.fdrl_experience_buffer = ReplayBuffer(
            capacity=fl_config.get("experience_collection_buffer_capacity", 100000)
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
    
    os.makedirs(data_dir, exist_ok=True)
    
    filepath = os.path.join(data_dir, "experiences.pkl")
    globals.fdrl_experience_buffer.save(filepath)
    print(f"[FDRL] Saved {len(globals.fdrl_experience_buffer)} experiences to {filepath}")
    
    if hasattr(globals, "fdrl_leo_experiences"):
        import pickle
        leo_filepath = os.path.join(data_dir, "leo_experiences.pkl")
        with open(leo_filepath, "wb") as f:
            pickle.dump(globals.fdrl_leo_experiences, f)
        print(f"[FDRL] Saved LEO-specific experiences to {leo_filepath}")


def run_single_collection():
    """Run a single simulation for experience collection."""
    config = globals.config
    fl_config = config.get("federated_learning", {})
    
    setup_fdrl_collection(config)
    
    fl_config["training_mode"] = True
    fl_config["enabled"] = True
    fl_config["save_experiences"] = True
    
    from src.main import main
    
    try:
        main()
    except Exception as e:
        print(f"[FDRL] Simulation failed: {e}")
        import traceback
        traceback.print_exc()
        raise
    
    save_fdrl_experiences(config)


def run_for_deadline(deadline, dry_run=False):
    """Run collection for a specific deadline. Returns True on success."""
    folder = get_deadline_folder(deadline)
    os.makedirs(folder, exist_ok=True)
    
    original_config = globals.config.copy()
    original_deadline = original_config.get("deadline")
    original_data_dir = original_config.get("federated_learning", {}).get("data_dir")
    
    try:
        globals.config["deadline"] = deadline
        globals.config["federated_learning"]["data_dir"] = folder
        
        print(f"\n[DEADLINE={deadline}] Starting collection...")
        
        reset_fdrl_state()
        cleanup_deadline_files(deadline)
        
        if dry_run:
            print(f"  Config deadline: {globals.config.get('deadline')}")
            print(f"  Config data_dir: {globals.config.get('federated_learning', {}).get('data_dir')}")
            print(f"  Output folder: {folder}")
            return True
        
        run_single_collection()
        
        if not verify_files(deadline):
            print(f"  Files not created or empty")
            return False
        
        print(f"  Success!")
        return True
        
    except Exception as e:
        print(f"  Exception: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        globals.config = original_config
        if original_deadline is not None:
            globals.config["deadline"] = original_deadline
        if original_data_dir is not None:
            globals.config["federated_learning"]["data_dir"] = original_data_dir


def main(dry_run=False):
    if dry_run:
        print("=" * 60)
        print("DRY RUN MODE - Testing deadline configuration")
        print("=" * 60)
    else:
        print("=" * 60)
        print("Collecting experiences for multiple deadlines")
        print("=" * 60)
    
    original_config = globals.config.copy()
    
    successful = []
    failed = []
    
    try:
        for deadline in DEADLINES:
            print(f"\n{'='*60}")
            print(f"Processing deadline: {deadline}")
            print(f"{'='*60}")
            
            retry = 0
            success = False
            
            while retry < MAX_RETRIES and not success:
                retry += 1
                print(f"  Attempt {retry}/{MAX_RETRIES}")
                
                try:
                    success = run_for_deadline(deadline, dry_run=dry_run)
                except Exception as e:
                    print(f"  Attempt {retry} failed: {e}")
                    success = False
                
                if not success and not dry_run:
                    cleanup_deadline_files(deadline)
                    if retry < MAX_RETRIES:
                        print(f"  Will retry...")
                        time.sleep(2)
            
            if success:
                successful.append(deadline)
            else:
                failed.append(deadline)
    
    finally:
        globals.config = original_config
    
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    
    if dry_run:
        print("Dry run complete. All configurations look correct.")
    elif failed:
        sys.exit(1)
    else:
        print("\nAll deadlines completed successfully!")


if __name__ == "__main__":
    if not hasattr(globals, "edge_servers_dict"):
        globals.edge_servers_dict = {}
    
    main(dry_run=args.dry_run)
