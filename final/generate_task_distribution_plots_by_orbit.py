import glob
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def generate_all_rolling_plots(base_path, out_dir="plots/rolling_orbits"):
    os.makedirs(out_dir, exist_ok=True)
    
    # Map the detailed actions to generic orbits
    orbit_mapping = {
        "AP_LEO (Local)": "LEO", 
        "AP_LEO": "LEO", 
        "CLIENT_LEO": "LEO",
        "FOG_MEO": "MEO", 
        "CLOUD_GEO": "GEO"
    }
    colors = {"LEO": "#1f77b4", "MEO": "#ff7f0e", "GEO": "#2ca02c"}
    
    plots_generated = 0

    for root, dirs, files in os.walk(base_path):
        csv_files = glob.glob(os.path.join(root, "fdrl_decisions_log_seed*.csv"))
        if not csv_files:
            continue
            
        # Create a clean name based on the folder path
        rel_path = os.path.relpath(root, base_path)
        safe_name = rel_path.replace(os.sep, "_").replace(" ", "_")
        
        dfs = []
        for f in csv_files:
            try:
                df = pd.read_csv(f)
                dfs.append(df)
            except Exception as e:
                print(f"Error reading {f}: {e}")
                
        if not dfs:
            continue
            
        combined_df = pd.concat(dfs, ignore_index=True)
        
        # Only evaluate tasks that were actually accepted by the network
        if "Status" in combined_df.columns:
            combined_df = combined_df[combined_df["Status"] == "ACCEPTED"]
            
        if "Action" not in combined_df.columns or "Time" not in combined_df.columns:
            print(f"Skipping {root} - Missing 'Action' or 'Time' columns")
            continue
            
        combined_df["Orbit"] = combined_df["Action"].map(orbit_mapping)
        combined_df = combined_df.dropna(subset=["Orbit"])
        
        if combined_df.empty:
            print(f"No valid assignments in {root}")
            continue
            
        # Hardcode 5-second window exactly like your other rolling plots
        window_size = 5
        combined_df["time_window"] = (combined_df["Time"] // window_size) * window_size
        
        # Calculate percentages per time window
        counts = combined_df.groupby(["time_window", "Orbit"]).size().unstack(fill_value=0)
        
        # Avoid division by zero in empty windows
        window_totals = counts.sum(axis=1)
        percentages = counts.div(window_totals.replace(0, 1), axis=0) * 100
        
        plt.figure(figsize=(10, 6))
        sns.set_theme(style="whitegrid")
        
        for orbit in ["LEO", "MEO", "GEO"]:
            if orbit in percentages.columns:
                sns.lineplot(
                    x=percentages.index, 
                    y=percentages[orbit], 
                    label=orbit, 
                    color=colors[orbit],
                    linewidth=2
                )
                
        # Format the title to look clean (e.g., "10 reqs - bandwidth - 25ximage - time-priority")
        title_str = rel_path.replace(os.sep, " - ")
        plt.title(f"Rolling Job Assignment ({title_str})")
        plt.xlabel("Simulation Time (s)")
        plt.ylabel("Assignment Percentage (%)")
        plt.ylim(0, 105)
        plt.xlim(0, 300)
        plt.legend(title="Target Orbit", bbox_to_anchor=(1.05, 1), loc="upper left")
        
        out_file = os.path.join(out_dir, f"rolling_{safe_name}.png")
        plt.savefig(out_file, bbox_inches="tight", dpi=300)
        plt.close()
        
        print(f"Saved plot: {out_file}")
        plots_generated += 1

    print(f"\nDone! Generated {plots_generated} rolling orbit plots in '{out_dir}'.")


if __name__ == '__main__':
    target_directory = os.path.expanduser("~/Music/dqn_256_altered")
    generate_all_rolling_plots(target_directory)