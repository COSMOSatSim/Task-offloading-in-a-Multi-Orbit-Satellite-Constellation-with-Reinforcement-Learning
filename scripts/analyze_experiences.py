"""
Analyze collected FDRL experience files.
This script provides comprehensive statistics about the collected experiences,
including satellite type distribution (LEO, MEO, GEO), reward analysis,
action distribution, and state feature statistics.
"""

import pickle
import os
import sys
import numpy as np
from collections import defaultdict, Counter
from pathlib import Path


def load_experiences(filepath):
    """Load experiences from a .pkl file."""
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    return data


def get_satellite_type_from_state(state):
    """
    Extract satellite type from state vector.
    
    State structure (25 dimensions):
    - Indices 0-3: Task type one-hot (CPU_Intensive, CPU_and_Data_Intensive, Generic_Service, Batch)
    - Index 4: normalized image size (weight)
    - Index 5: d_cpu
    - Index 6: d_net
    - Index 7: deadline
    - Index 8: required_ram
    - Index 9: required_disk
    - Indices 10-12: Satellite type one-hot (LEO, MEO, GEO)
    - Remaining: Server features (energy, queue, util) and network features
    """
    # Satellite type is at indices 10, 11, 12
    sat_type_onehot = state[10:13]
    sat_types = ["LEO", "MEO", "GEO"]
    for i, sat_type in enumerate(sat_types):
        if sat_type_onehot[i] == 1.0:
            return sat_type
    return "UNKNOWN"


def get_task_type_from_state(state):
    """Extract task type from state vector."""
    task_type_onehot = state[0:4]
    task_types = ["CPU_Intensive", "CPU_and_Data_Intensive", "Generic_Service", "Batch"]
    for i, task_type in enumerate(task_types):
        if task_type_onehot[i] == 1.0:
            return task_type
    return "UNKNOWN"


def analyze_main_buffer(experiences):
    """Analyze the main experience buffer."""
    print("\n" + "="*70)
    print("MAIN EXPERIENCE BUFFER ANALYSIS")
    print("="*70)
    
    if not experiences:
        print("No experiences found in main buffer!")
        return {}
    
    print(f"\nTotal experiences: {len(experiences)}")
    
    # Initialize counters
    sat_type_counts = Counter()
    task_type_counts = Counter()
    action_counts = Counter()
    rewards = []
    done_counts = Counter()
    
    # Feature statistics
    all_states = []
    
    for i, (state, action, reward, next_state, done) in enumerate(experiences):
        # Satellite type
        sat_type = get_satellite_type_from_state(state)
        sat_type_counts[sat_type] += 1
        
        # Task type
        task_type = get_task_type_from_state(state)
        task_type_counts[task_type] += 1
        
        # Action
        action_counts[action] += 1
        
        # Reward
        rewards.append(reward)
        
        # Done flag
        done_counts[done] += 1
        
        # Store state for feature analysis
        all_states.append(state)
    
    all_states = np.array(all_states)
    
    # Print satellite type distribution
    print("\n--- Satellite Type Distribution ---")
    total = len(experiences)
    for sat_type, count in sorted(sat_type_counts.items()):
        percentage = (count / total) * 100
        print(f"  {sat_type}: {count:,} ({percentage:.2f}%)")
    
    # Print task type distribution
    print("\n--- Task Type Distribution ---")
    for task_type, count in sorted(task_type_counts.items()):
        percentage = (count / total) * 100
        print(f"  {task_type}: {count:,} ({percentage:.2f}%)")
    
    # Print action distribution
    print("\n--- Action Distribution ---")
    for action, count in sorted(action_counts.items()):
        percentage = (count / total) * 100
        print(f"  Action {action}: {count:,} ({percentage:.2f}%)")
    
    # Print reward statistics
    print("\n--- Reward Statistics ---")
    rewards = np.array(rewards)
    print(f"  Min reward: {rewards.min():.4f}")
    print(f"  Max reward: {rewards.max():.4f}")
    print(f"  Mean reward: {rewards.mean():.4f}")
    print(f"  Median reward: {np.median(rewards):.4f}")
    print(f"  Std reward: {rewards.std():.4f}")
    print(f"  Positive rewards: {(rewards > 0).sum():,} ({(rewards > 0).mean()*100:.2f}%)")
    print(f"  Negative rewards: {(rewards < 0).sum():,} ({(rewards < 0).mean()*100:.2f}%)")
    print(f"  Zero rewards: {(rewards == 0).sum():,} ({(rewards == 0).mean()*100:.2f}%)")
    
    # Print done flag distribution
    print("\n--- Episode Completion ---")
    for done, count in sorted(done_counts.items()):
        percentage = (count / total) * 100
        done_str = "Completed" if done else "Incomplete"
        print(f"  {done_str}: {count:,} ({percentage:.2f}%)")
    
    # Feature statistics
    print("\n--- State Feature Statistics (normalized values) ---")
    feature_names = [
        "Task: CPU_Intensive", "Task: CPU_and_Data_Intensive", "Task: Generic_Service", "Task: Batch",
        "Task: weight", "Task: d_cpu", "Task: d_net", "Task: deadline", 
        "Task: required_ram", "Task: required_disk",
        "Server: LEO", "Server: MEO", "Server: GEO",
        "Server: energy", "Server: queue_cpu", "Server: queue_net", 
        "Server: cpu_util", "Server: net_util", "Server: storage_util",
        "Network: neighbor_count", "Network: avg_latency", "Network: avg_bandwidth",
        "Network: time_in_orbit", "Network: visibility_score"
    ]
    
    for i, name in enumerate(feature_names):
        if i < all_states.shape[1]:
            col = all_states[:, i]
            print(f"  [{i:2d}] {name:40s} | min: {col.min():.4f}, max: {col.max():.4f}, mean: {col.mean():.4f}")
    
    return {
        "total": len(experiences),
        "satellite_types": dict(sat_type_counts),
        "task_types": dict(task_type_counts),
        "actions": dict(action_counts),
        "rewards": {
            "min": float(rewards.min()),
            "max": float(rewards.max()),
            "mean": float(rewards.mean()),
            "median": float(np.median(rewards)),
            "std": float(rewards.std())
        }
    }


def analyze_leo_experiences(leo_experiences):
    """Analyze the LEO-specific experiences."""
    print("\n" + "="*70)
    print("LEO EXPERIENCE ANALYSIS")
    print("="*70)
    
    if not leo_experiences:
        print("No LEO experiences found!")
        return {}
    
    print(f"\nNumber of LEO servers: {len(leo_experiences)}")
    
    total_leo_experiences = 0
    server_stats = {}
    
    for server_name, experiences in sorted(leo_experiences.items()):
        total_leo_experiences += len(experiences)
        
        if experiences:
            rewards = np.array([exp[2] for exp in experiences])
            server_stats[server_name] = {
                "count": len(experiences),
                "reward_min": float(rewards.min()),
                "reward_max": float(rewards.max()),
                "reward_mean": float(rewards.mean())
            }
    
    print(f"Total LEO experiences: {total_leo_experiences:,}")
    
    print("\n--- Per-LEO Server Statistics ---")
    print(f"{'Server':<30} {'Experiences':>12} {'Avg Reward':>12} {'Min Reward':>12} {'Max Reward':>12}")
    print("-" * 90)
    
    for server_name, stats in sorted(server_stats.items(), key=lambda x: x[1]['count'], reverse=True):
        print(f"{server_name:<30} {stats['count']:>12,} {stats['reward_mean']:>12.4f} "
              f"{stats['reward_min']:>12.4f} {stats['reward_max']:>12.4f}")
    
    # Reward distribution across all LEO
    all_leo_rewards = np.concatenate([
        np.array([exp[2] for exp in exps])
        for exps in leo_experiences.values()
        if exps
    ])
    
    print("\n--- Overall LEO Reward Statistics ---")
    print(f"  Min reward: {all_leo_rewards.min():.4f}")
    print(f"  Max reward: {all_leo_rewards.max():.4f}")
    print(f"  Mean reward: {all_leo_rewards.mean():.4f}")
    print(f"  Median reward: {np.median(all_leo_rewards):.4f}")
    print(f"  Std reward: {all_leo_rewards.std():.4f}")
    
    return {
        "total": total_leo_experiences,
        "server_count": len(leo_experiences),
        "server_stats": server_stats
    }


def compare_distributions(main_stats, leo_stats):
    """Compare main buffer and LEO-specific statistics."""
    print("\n" + "="*70)
    print("COMPARISON: MAIN BUFFER vs LEO EXPERIENCES")
    print("="*70)
    
    main_total = main_stats.get("total", 0)
    leo_total = leo_stats.get("total", 0)
    
    if main_total == 0 or leo_total == 0:
        print("Not enough data for comparison")
        return
    
    print(f"\nTotal experiences:")
    print(f"  Main buffer: {main_total:,}")
    print(f"  LEO only:    {leo_total:,}")
    print(f"  LEO percentage of main: {(leo_total/main_total)*100:.2f}%")
    
    # Compare satellite types
    print(f"\nSatellite type distribution (Main buffer):")
    for sat_type, count in sorted(main_stats.get("satellite_types", {}).items()):
        pct = (count/main_total)*100
        print(f"  {sat_type}: {pct:.2f}%")
    
    # Compare rewards
    main_rewards = main_stats.get("rewards", {})
    print(f"\nReward comparison:")
    print(f"  {'Metric':<15} {'Main Buffer':>15} {'LEO Only':>15}")
    print(f"  {'-'*15} {'-'*15} {'-'*15}")
    
    for metric in ["min", "max", "mean", "median", "std"]:
        main_val = main_rewards.get(metric, 0)
        print(f"  {metric:<15} {main_val:>15.4f} {'N/A':>15}")


def print_summary(main_stats, leo_stats):
    """Print a concise summary."""
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    print(f"\nMain experience buffer:")
    print(f"  Total experiences: {main_stats.get('total', 0):,}")
    
    sat_types = main_stats.get("satellite_types", {})
    if sat_types:
        print(f"  Satellite types:")
        for sat_type, count in sorted(sat_types.items()):
            print(f"    {sat_type}: {count:,} ({count/main_stats.get('total', 1)*100:.2f}%)")
    
    rewards = main_stats.get("rewards", {})
    print(f"  Reward range: [{rewards.get('min', 'N/A'):.4f}, {rewards.get('max', 'N/A'):.4f}]")
    print(f"  Average reward: {rewards.get('mean', 'N/A'):.4f}")
    
    print(f"\nLEO experiences:")
    print(f"  Total LEO experiences: {leo_stats.get('total', 0):,}")
    print(f"  Number of LEO servers: {leo_stats.get('server_count', 0)}")


def main():
    """Main analysis function."""
    # Default data directory
    data_dir = "data/fdrl_experiences"
    
    # Check if files exist
    experiences_file = os.path.join(data_dir, "experiences.pkl")
    leo_file = os.path.join(data_dir, "leo_experiences.pkl")
    
    # Parse command line arguments
    import argparse
    parser = argparse.ArgumentParser(description='Analyze FDRL experience files')
    parser.add_argument('--data-dir', default=data_dir, help='Directory containing experience files')
    args = parser.parse_args()
    
    data_dir = args.data_dir
    experiences_file = os.path.join(data_dir, "experiences.pkl")
    leo_file = os.path.join(data_dir, "leo_experiences.pkl")
    
    # Check if files exist
    if not os.path.exists(experiences_file):
        print(f"Error: experiences.pkl not found at {experiences_file}")
        sys.exit(1)
    
    if not os.path.exists(leo_file):
        print(f"Warning: leo_experiences.pkl not found at {leo_file}")
    
    print("Loading experience files...")
    
    # Load main experiences
    main_experiences = load_experiences(experiences_file)
    print(f"  Loaded {len(main_experiences):,} experiences from {experiences_file}")
    
    # Load LEO experiences
    leo_experiences = {}
    if os.path.exists(leo_file):
        leo_experiences = load_experiences(leo_file)
        total_leo = sum(len(v) for v in leo_experiences.values())
        print(f"  Loaded {total_leo:,} LEO experiences from {leo_file}")
    
    # Analyze
    main_stats = analyze_main_buffer(main_experiences)
    leo_stats = analyze_leo_experiences(leo_experiences)
    
    # Compare
    compare_distributions(main_stats, leo_stats)
    
    # Summary
    print_summary(main_stats, leo_stats)
    
    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()
