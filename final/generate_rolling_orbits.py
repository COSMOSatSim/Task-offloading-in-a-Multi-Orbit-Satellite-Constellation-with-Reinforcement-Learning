import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

def generate_rolling_orbit_plots(algorithms, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rates = [2, 4, 6, 8, 10]
    
    # Map detailed actions to the three main orbits
    orbit_mapping = {
        "AP_LEO": "LEO", "CLIENT_LEO": "LEO",
        "FOG_MEO": "MEO", "CLOUD_GEO": "GEO",
        # Lowercase fallbacks just in case
        "ap_leo": "LEO", "client_leo": "LEO",
        "fog_meo": "MEO", "cloud_geo": "GEO"
    }
    
    colors = {"LEO": "#1f77b4", "MEO": "#ff7f0e", "GEO": "#2ca02c"}

    for rate in rates:
        df_list = []
        for prefix, label in algorithms:
            # Reading from the exact same files as generate_plots.py
            filename = f"./data/{prefix}_{rate}_reqs.csv"
            if not os.path.exists(filename):
                print(f"Warning: Missing file {filename}. Skipping.")
                continue
            
            df = pd.read_csv(filename)
            df["Algorithm"] = label
            df_list.append(df)
        
        if not df_list:
            continue
            
        combined_df = pd.concat(df_list, ignore_index=True)
        
        # Locate the action/orbit column dynamically
        action_col = next((col for col in ["Action", "action", "target_orbit", "TargetOrbit"] if col in combined_df.columns), None)
        
        if not action_col:
            print(f"Warning: No valid Action column found in data for {rate} req/s. Ensure your reqs.csv files log this data.")
            continue
            
        combined_df["Orbit"] = combined_df[action_col].map(orbit_mapping)
        combined_df = combined_df.dropna(subset=["Orbit"])
        
        if combined_df.empty:
            continue
            
        # Hardcode 5-second window exactly like your other rolling plots
        combined_df["time_window"] = (combined_df["time"] // 5) * 5
        
        # Calculate percentages per Algorithm, Seed, and Time Window
        total_counts = combined_df.groupby(["Algorithm", "seed", "time_window"]).size().reset_index(name="total_tasks")
        orbit_counts = combined_df.groupby(["Algorithm", "seed", "time_window", "Orbit"]).size().reset_index(name="orbit_tasks")
        
        merged = pd.merge(orbit_counts, total_counts, on=["Algorithm", "seed", "time_window"])
        merged["Percentage"] = (merged["orbit_tasks"] / merged["total_tasks"]) * 100
        
        # Generate a separate 3-line plot for each algorithm to prevent line clutter
        for label in combined_df["Algorithm"].unique():
            algo_data = merged[merged["Algorithm"] == label]
            
            plt.figure(figsize=(10, 6))
            sns.set_theme(style="whitegrid")
            
            sns.lineplot(
                data=algo_data,
                x="time_window",
                y="Percentage",
                hue="Orbit",
                palette=colors,
                errorbar=("ci", 95),
                linewidth=2
            )
            
            safe_label = label.replace(" ", "_").lower()
            plt.title(f"Rolling Job Assignment by Orbit ({label}) - {rate} req/s")
            plt.xlabel("Simulation Time (s)")
            plt.ylabel("Assignment Percentage (%)")
            plt.ylim(0, 105)
            plt.xlim(0, 300)
            plt.legend(title="Target Orbit", bbox_to_anchor=(1.05, 1), loc="upper left")
            
            plt.savefig(f"{out_dir}/plot_rolling_orbit_{rate}_reqs_{safe_label}.png", bbox_inches="tight", dpi=300)
            plt.close()

if __name__ == "__main__":
    configs = [
        # Scaling Comparisons (All variations of a single type)
        ([("baseline_detailed", "Round Robin Baseline"), ("baseline_detailed_10xsize", "Round Robin Baseline 10x Size"), ("baseline_detailed_25xsize", "Round Robin Baseline 25x Size"), ("baseline_detailed_50xsize", "Round Robin Baseline 50x Size")], "comparisons/all_baselines"),
        
        ([("dqn_256_detailed", "DQN 256"), ("dqn_256_detailed_10ximage", "DQN 256 10x Image"), ("dqn_256_detailed_25ximage", "DQN 256 25x Image"), ("dqn_256_detailed_50ximage", "DQN 256 50x Image")], "comparisons/all_dqn_normal"),
        
        ([("dqn_256_time-priority_detailed", "DQN 256 Time Priority"), ("dqn_256_time-priority_detailed_10ximage", "DQN 256 Time Priority 10x Image"), ("dqn_256_time-priority_detailed_25ximage", "DQN 256 Time Priority 25x Image"), ("dqn_256_time-priority_detailed_50ximage", "DQN 256 Time Priority 50x Image")], "comparisons/all_dqn_time"),

        ([("dqn_256_detailed", "DQN 256"), ("dqn_256_time-priority_detailed", "DQN 256 Time Priority"), ("baseline_detailed", "Round Robin Baseline")], "comparisons/dqn_normal_vs_time"),

        ([("dqn_256_detailed_10ximage", "DQN 256 10x Image"), ("dqn_256_time-priority_detailed_10ximage", "DQN 256 Time Priority 10x Image"), ("baseline_detailed_10xsize", "Round Robin Baseline 10x Size")], "comparisons/dqn_normal_vs_time_10x"),

        ([("dqn_256_detailed_25ximage", "DQN 256 25x Image"), ("dqn_256_time-priority_detailed_25ximage", "DQN 256 Time Priority 25x Image"), ("baseline_detailed_25xsize", "Round Robin Baseline 25x Size")], "comparisons/dqn_normal_vs_time_25x"),

        ([("dqn_256_detailed_50ximage", "DQN 256 50x Image"), ("dqn_256_time-priority_detailed_50ximage", "DQN 256 Time Priority 50x Image"), ("baseline_detailed_50xsize", "Round Robin Baseline 50x Size")], "comparisons/dqn_normal_vs_time_50x"),

        # Cross-Comparisons (Baseline vs Normal vs Time Priority at specific scales)
        ([("baseline_detailed", "Round Robin Baseline"), ("dqn_256_detailed", "DQN 256"), ("dqn_256_time-priority_detailed", "DQN 256 Time Priority")], "comparisons/cross_compare_normal"),
        
        ([("baseline_detailed_10xsize", "Round Robin Baseline 10x Size"), ("dqn_256_detailed_10ximage", "DQN 256 10x Image"), ("dqn_256_time-priority_detailed_10ximage", "DQN 256 Time Priority 10x Image")], "comparisons/cross_compare_10x"),
        
        ([("baseline_detailed_25xsize", "Round Robin Baseline 25x Size"), ("dqn_256_detailed_25ximage", "DQN 256 25x Image"), ("dqn_256_time-priority_detailed_25ximage", "DQN 256 Time Priority 25x Image")], "comparisons/cross_compare_25x"),
        
        ([("baseline_detailed_50xsize", "Round Robin Baseline 50x Size"), ("dqn_256_detailed_50ximage", "DQN 256 50x Image"), ("dqn_256_time-priority_detailed_50ximage", "DQN 256 Time Priority 50x Image")], "comparisons/cross_compare_50x"),

    ]
    
    for algorithms, out_dir in configs:
        generate_rolling_orbit_plots(algorithms, out_dir)