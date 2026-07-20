#!/usr/bin/env python3
"""Compare parameters_used files to check for differences."""

import json
import glob
import os
import sys
from pathlib import Path


def load_params_file(filepath):
    """Load a parameters_used JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def flatten_config(config, parent_key='', sep='_'):
    """Flatten a nested config dict into a single level with dot-separated keys."""
    items = []
    if isinstance(config, dict):
        for k, v in config.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(flatten_config(v, new_key, sep=sep).items())
            else:
                items.append((new_key, v))
    return dict(items)


def compare_all_parameters(params_dir="results/parameters", output_file=None):
    """Compare all parameters_used files in the directory."""
    params_files = sorted(glob.glob(os.path.join(params_dir, "parameters_used_*.json")))
    
    # Redirect output to file if specified
    if output_file:
        original_stdout = sys.stdout
        sys.stdout = open(output_file, 'w')
    
    try:
        if not params_files:
            print(f"No parameters_used files found in {params_dir}")
            return
        
        print(f"Found {len(params_files)} parameter files to compare\n")
        
        # Load all files
        all_params = []
        for filepath in params_files:
            try:
                data = load_params_file(filepath)
                data['_filepath'] = filepath
                all_params.append(data)
                print(f"  Loaded: {os.path.basename(filepath)}")
                print(f"    Algorithm: {data['algorithm']}, Seed: {data['seed']}, Time: {data['timestamp']}")
            except Exception as e:
                print(f"  ERROR loading {filepath}: {e}")
        
        print("\n" + "="*70)
        print("COMPARISON RESULTS")
        print("="*70)
        
        # Compare each pair
        differences_found = False
        for i in range(len(all_params)):
            for j in range(i + 1, len(all_params)):
                p1 = all_params[i]
                p2 = all_params[j]
                
                # Skip if same algorithm and seed (shouldn't happen but just in case)
                if p1['algorithm'] == p2['algorithm'] and p1['seed'] == p2['seed']:
                    continue
                
                # Check if configs differ
                config1 = p1['config']
                config2 = p2['config']
                
                # Flatten for easier comparison
                flat1 = flatten_config(config1)
                flat2 = flatten_config(config2)
                
                # Find differences
                diff_keys = set(flat1.keys()) ^ set(flat2.keys())
                same_keys = set(flat1.keys()) & set(flat2.keys())
                
                value_diffs = {}
                for key in same_keys:
                    if flat1[key] != flat2[key]:
                        value_diffs[key] = (flat1[key], flat2[key])
                
                # Check if differences are only seed and/or Routing_algorithm (expected between different algos)
                expected_diff_keys = {'seed'}
                expected_diff_keys.update(k for k in value_diffs if k.startswith('Routing_algorithm_'))
                if not diff_keys and set(value_diffs.keys()) == expected_diff_keys:
                    continue
                
                if diff_keys or value_diffs:
                    differences_found = True
                    print(f"\n--- DIFFERENCE between ---")
                    print(f"  {os.path.basename(p1['_filepath'])}")
                    print(f"  and")
                    print(f"  {os.path.basename(p2['_filepath'])}")
                    
                    if diff_keys:
                        print(f"\n  Keys only in first: {sorted(diff_keys & set(flat1.keys()))}")
                        print(f"  Keys only in second: {sorted(diff_keys & set(flat2.keys()))}")
                    
                    if value_diffs:
                        print(f"\n  Different values:")
                        for key, (v1, v2) in sorted(value_diffs.items()):
                            print(f"    {key}: {v1} != {v2}")
        
        if not differences_found:
            print("\nAll parameter files have IDENTICAL configurations (except seed)!")
        
        print("\n" + "="*70)
        print("SUMMARY")
        print("="*70)
        
        # Show unique algorithm/seed combinations
        unique_combos = set()
        for p in all_params:
            unique_combos.add((p['algorithm'], p['seed']))
        
        print(f"Unique (algorithm, seed) combinations: {len(unique_combos)}")
        for algo, seed in sorted(unique_combos):
            count = sum(1 for p in all_params if p['algorithm'] == algo and p['seed'] == seed)
            print(f"  {algo}, seed={seed}: {count} file(s)")
    
    finally:
        if output_file:
            sys.stdout.close()
            sys.stdout = original_stdout
            print(f"Output written to {output_file}")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        compare_all_parameters(sys.argv[1], output_file=sys.argv[2])
    elif len(sys.argv) > 1:
        compare_all_parameters(sys.argv[1])
    else:
        compare_all_parameters()
