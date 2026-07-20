"""
Offline hierarchical FDRL training.
Loads collected experiences and trains the hierarchical DQN model.
"""

import os
import sys
import torch
import json
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.federated_learning.trainer import FDRLOrchestrator
from src.core import globals


def load_experiences(config):
    """Load experiences from file."""
    fl_config = config.get("federated_learning", {})
    data_dir = fl_config.get("data_dir", "data/fdrl_experiences")
    filename = fl_config.get("experience_file", "experiences.pkl")
    
    filepath = os.path.join(data_dir, filename)
    
    if not os.path.exists(filepath):
        print(f"[FDRL] Experience file not found: {filepath}")
        return None
    
    import pickle
    with open(filepath, 'rb') as f:
        experiences = pickle.load(f)
    
    print(f"[FDRL] Loaded {len(experiences)} experiences")
    return experiences


def get_satellite_names_from_topology(config):
    """Get lists of LEO, MEO, GEO satellite names from the topology configuration."""
    try:
        # Try to get satellite names from topology
        leo_names = []
        meo_names = []
        geo_names = []
        
        # If we have edge_servers available, extract names and types
        if hasattr(globals, 'edge_servers') and globals.edge_servers:
            from src.classes.StaticSatellite import get_satellite_type
            
            for server in globals.edge_servers:
                if server is None:
                    continue
                sat_type = get_satellite_type(server.satellite)
                if sat_type == "LEO":
                    leo_names.append(server.name)
                elif sat_type == "MEO":
                    meo_names.append(server.name)
                elif sat_type == "GEO":
                    geo_names.append(server.name)
        
        # If we didn't get any satellites from the current state, use config defaults
        if not leo_names:
            num_leo = config.get("access_point", 5) * 8  # Estimate based on access points
            leo_names = [f"LEO-{i}" for i in range(num_leo)]
        
        if not meo_names:
            num_meo = config.get("num_MEO_satellites", 9)
            meo_names = [f"MEO-{i}" for i in range(num_meo)]
        
        if not geo_names:
            num_geo = config.get("num_GEO_satellites", 3)
            geo_names = [f"GEO-{i}" for i in range(num_geo)]
        
        print(f"[FDRL] Using satellite names: {len(leo_names)} LEO, {len(meo_names)} MEO, {len(geo_names)} GEO")
        return leo_names, meo_names, geo_names
        
    except Exception as e:
        print(f"[FDRL] Error getting satellite names from topology: {e}")
        # Fallback to default names
        leo_names = [f"LEO-{i}" for i in range(40)]  # Assume 40 active LEO satellites
        meo_names = [f"MEO-{i}" for i in range(9)]
        geo_names = [f"GEO-{i}" for i in range(3)]
        return leo_names, meo_names, geo_names


def distribute_experiences_to_leo(experiences, leo_names):
    """Distribute experiences to LEO satellites (simulate data partitioning)."""
    from collections import defaultdict
    
    # Group experiences by some criterion (e.g., satellite ID in state)
    leo_experiences = defaultdict(list)
    
    for exp in experiences:
        # Simple round-robin distribution
        leo_idx = random.randint(0, len(leo_names) - 1)
        leo_experiences[leo_names[leo_idx]].append(exp)
    
    return leo_experiences


def train_hierarchical_model(config, experiences):
    """Train the hierarchical FDRL model."""
    fl_config = config.get("federated_learning", {})
    
    # Get satellite names
    leo_names, meo_names, geo_names = get_satellite_names_from_topology(config)
    
    # Initialize orchestrator
    orchestrator = FDRLOrchestrator(config)
    orchestrator.create_hierarchy(leo_names, meo_names, geo_names)
    
    print(f"[FDRL] Created hierarchy with {len(leo_names)} LEO, {len(meo_names)} MEO, {len(geo_names)} GEO")
    
    # Distribute experiences to LEO trainers
    leo_experiences = distribute_experiences_to_leo(experiences, leo_names)
    
    total_distributed = 0
    for leo_name, exp_list in leo_experiences.items():
        if leo_name in orchestrator.leo_trainers:
            for exp in exp_list:
                state, action, reward, next_state, done = exp
                orchestrator.leo_trainers[leo_name].add_experience(
                    state, action, reward, next_state, done
                )
            total_distributed += len(exp_list)
            print(f"[FDRL] Distributed {len(exp_list)} experiences to {leo_name}")
    
    print(f"[FDRL] Total experiences distributed: {total_distributed}")
    
    # Run training
    num_rounds = fl_config.get("num_training_rounds", 50)
    print(f"[FDRL] Starting hierarchical training for {num_rounds} rounds...")
    orchestrator.run_training(num_rounds)
    
    return orchestrator


def main():
    from src.core import globals
    config = globals.config
    
    fl_config = config.get("federated_learning", {})
    
    # Load experiences
    raw_experiences = load_experiences(config)
    if raw_experiences is None or len(raw_experiences) == 0:
        print("[FDRL] No experiences to train on. Run collect_experiences.py first.")
        return
        
    # Retroactively scale down rewards to avoid recollecting data
    experiences = []
    for state, action, reward, next_state, done in raw_experiences:
        if reward <= -1000.0:
            scaled_reward = -1.0
        else:
            scaled_reward = reward / 1000.0
        experiences.append((state, action, scaled_reward, next_state, done))
    
    # Train the model
    orchestrator = train_hierarchical_model(config, experiences)
    
    # Save global model
    model_path = fl_config.get("model_path", "models/dqn_global.pth")
    os.makedirs(os.path.dirname(model_path) if os.path.dirname(model_path) else '.', exist_ok=True)
    orchestrator.save_global_model(model_path)
    
    print(f"[FDRL] Training complete. Model saved to {model_path}")
    
    # Print some statistics
    print("[FDRL] Training Statistics:")
    for leo_name, trainer in orchestrator.leo_trainers.items():
        print(f"  {leo_name}: {trainer.total_experiences} experiences, {trainer.training_steps} training steps")


if __name__ == "__main__":
    main()