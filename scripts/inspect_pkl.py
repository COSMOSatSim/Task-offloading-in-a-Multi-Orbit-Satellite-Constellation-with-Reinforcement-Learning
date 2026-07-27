import pickle
import numpy as np
from collections import Counter, defaultdict
import sys
import os

def inspect_pkl(file_path):
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return

    print(f"Loading {file_path}...")
    try:
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
    except Exception as e:
        print(f"Failed to load pickle file: {e}")
        return

    # Handle both dict structure (leo_experiences) and list structure (fallback)
    if isinstance(data, dict):
        sat_count = len(data.keys())
        print(f"\nFound dictionary with {sat_count} LEO satellite keys.")
    elif isinstance(data, list):
        print("\nFound flat list of experiences.")
        data = {"ALL_DATA": data}
    else:
        print(f"Unknown data structure: {type(data)}")
        return

    total_exps = 0
    action_counts = Counter()
    rewards = []
    
    # Iterate through the experiences
    for sat_name, exp_list in data.items():
        total_exps += len(exp_list)
        for exp in exp_list:
            # exp shape: (state, action, reward, next_state, done)
            state, action, reward, next_state, done = exp
            action_counts[action] += 1
            rewards.append(reward)

    if total_exps == 0:
        print("Dataset is empty.")
        return

    print(f"\n{'='*50}")
    print(f"DATASET ANALYSIS")
    print(f"{'='*50}")
    print(f"Total Experiences: {total_exps}")
    
    print("\nACTION DISTRIBUTION:")
    action_map = {0: "AP_LEO", 1: "CLIENT_LEO", 2: "FOG_MEO", 3: "CLOUD_GEO"}
    for a in sorted(action_counts.keys()):
        count = action_counts[a]
        pct = (count / total_exps) * 100
        print(f"  - {action_map.get(a, f'UNKNOWN ({a})'):<12}: {count:<8} ({pct:.2f}%)")

    print("\nREWARD STATISTICS (Raw data inside the file):")
    print(f"  - Min Reward  : {min(rewards):.4f}")
    print(f"  - Max Reward  : {max(rewards):.4f}")
    print(f"  - Mean Reward : {np.mean(rewards):.4f}")

    # Inspect the state array size of the first valid experience
    for sat_name, exp_list in data.items():
        if exp_list:
            sample_state = exp_list[0][0]
            print(f"\nSTATE VECTOR:")
            print(f"  - Shape/Length: {len(sample_state)}")
            print(f"  - First sample: {sample_state}")
            break
    print(f"{'='*50}")

    action_names = {0: "AP_LEO (Local)", 1: "CLIENT_LEO", 2: "FOG_MEO", 3: "CLOUD_GEO"}
    rewards_by_action = defaultdict(list)

    for leo_id, experiences in data.items():
        for (state, action, reward, next_state, done) in experiences:
            rewards_by_action[action].append(reward)

    for a, name in action_names.items():
        r = np.array(rewards_by_action[a])
        print(f"{name:16s} n={len(r):6d}  mean={r.mean():8.4f}  median={np.median(r):8.4f}  "
            f"std={r.std():8.4f}  min={r.min():8.4f}  max={r.max():8.4f}")

if __name__ == "__main__":
    # Target the default experience file path
    target_file = "data/fdrl_experiences/leo_experiences.pkl"
    if len(sys.argv) > 1:
        target_file = sys.argv[1]
        
    inspect_pkl(target_file)