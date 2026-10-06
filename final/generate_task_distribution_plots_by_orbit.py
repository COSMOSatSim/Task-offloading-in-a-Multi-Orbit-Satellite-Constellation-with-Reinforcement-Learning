import glob
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def generate_advanced_orbit_plots(base_path, out_dir="plots/advanced_orbits"):
    os.makedirs(out_dir, exist_ok=True)
    
    # Map the detailed actions to generic orbits
    orbit_mapping = {
        "AP_LEO (Local)": "LEO", 
        "AP_LEO": "LEO", 
        "CLIENT_LEO": "LEO",
        "FOG_MEO": "MEO", 
        "CLOUD_GEO": "GEO"
    }
    
    # Color palette including the success rate overlay
    colors = {
        "LEO": "#1f77b4", 
        "MEO": "#ff7f0e", 
        "GEO": "#2ca02c",
        "Success Rate": "black"
    }
    
    plots_generated = 0

    for root, dirs, files in os.walk(base_path):
        csv_files = glob.glob(os.path.join(root, "fdrl_decisions_log_seed*.csv"))
        if not csv_files:
            continue
            
        rel_path = os.path.relpath(root, base_path)
        safe_name = rel_path.replace(os.sep, "_").replace(" ", "_")
        title_str = rel_path.replace(os.sep, " - ")
        
        dfs = []
        for f in csv_files:
            try:
                df = pd.read_csv(f)
                dfs.append(df)
            except Exception as e:
                print(f"Error reading {f}: {e}")
                
        if not dfs:
            continue
            
        df = pd.concat(dfs, ignore_index=True)
        
        if "Action" not in df.columns or "Time" not in df.columns or "Status" not in df.columns:
            print(f"Skipping {root} - Missing required columns")
            continue
            
        df["Orbit"] = df["Action"].map(orbit_mapping)
        window_size = 5
        df["time_window"] = (df["Time"] // window_size) * window_size
        
        total_per_window = df.groupby("time_window").size()
        
        accepted_df = df[df["Status"] == "ACCEPTED"]
        accepted_per_window = accepted_df.groupby("time_window").size()
        
        rolling_success = (accepted_per_window / total_per_window).fillna(0) * 100
        
        orbit_counts = accepted_df.dropna(subset=["Orbit"]).groupby(["time_window", "Orbit"]).size().unstack(fill_value=0)
        window_accepted_totals = orbit_counts.sum(axis=1)
        orbit_percentages = orbit_counts.div(window_accepted_totals.replace(0, 1), axis=0) * 100
        
        all_windows = total_per_window.index
        rolling_success = rolling_success.reindex(all_windows, fill_value=0)
        orbit_percentages = orbit_percentages.reindex(all_windows, fill_value=0)

        # --- Parse overall stats from breakdown.txt ---
        overall_success_rate = 0.0
        overall_orbit_dist = {"LEO": 0.0, "MEO": 0.0, "GEO": 0.0}
        
        breakdown_file = os.path.join(root, "breakdown.txt")
        if os.path.exists(breakdown_file):
            with open(breakdown_file, 'r') as bf:
                lines = bf.readlines()
                in_action_dist = False
                
                for line in lines:
                    if "Overall Completion" in line:
                        # Extract "85.50" from "Overall Completion    : 85.50% (855/1000)"
                        val_str = line.split(":")[1].split("%")[0].strip()
                        overall_success_rate = float(val_str)
                        
                    elif "ACTION DISTRIBUTION" in line:
                        in_action_dist = True
                        
                    elif in_action_dist and line.strip().startswith("-"):
                        # Extract action name and percentage
                        action_part = line.split(":")[0].replace("-", "").strip()
                        pct_part = line.split("(")[-1].replace("%)", "").strip()
                        
                        mapped_orbit = orbit_mapping.get(action_part)
                        if mapped_orbit:
                            overall_orbit_dist[mapped_orbit] += float(pct_part)
                            
                    elif in_action_dist and line.startswith("---"):
                        in_action_dist = False
                        
            # Normalize the distribution so the stacked bar adds up to 100% 
            # (since the text file percentages are calculated out of total tasks, including rejections)
            total_mapped = sum(overall_orbit_dist.values())
            if total_mapped > 0:
                for orbit in overall_orbit_dist:
                    overall_orbit_dist[orbit] = (overall_orbit_dist[orbit] / total_mapped) * 100
        else:
            print(f"Warning: breakdown.txt not found in {root}. Metrics will be 0.")

        sns.set_theme(style="whitegrid")

        # ==========================================
        # PLOT 1: Base Rolling Orbits (Original)
        # ==========================================
        plt.figure(figsize=(10, 6))
        for orbit in ["LEO", "MEO", "GEO"]:
            if orbit in orbit_percentages.columns:
                sns.lineplot(x=orbit_percentages.index, y=orbit_percentages[orbit], label=orbit, color=colors[orbit], linewidth=2)
                
        plt.title(f"Rolling Job Assignment ({title_str})")
        plt.xlabel("Simulation Time (s)")
        plt.ylabel("Assignment Percentage (%)")
        plt.ylim(0, 105)
        plt.xlim(0, 400)
        plt.legend(title="Target Orbit", bbox_to_anchor=(1.05, 1), loc="upper left")
        
        out_base = os.path.join(out_dir, f"400_sec_rolling_base_{safe_name}.png")
        plt.savefig(out_base, bbox_inches="tight", dpi=300)
        plt.close()

        # ==========================================
        # PLOT 2: Rolling Orbits + Success Rate
        # ==========================================
        plt.figure(figsize=(10, 6))
        for orbit in ["LEO", "MEO", "GEO"]:
            if orbit in orbit_percentages.columns:
                sns.lineplot(x=orbit_percentages.index, y=orbit_percentages[orbit], label=orbit, color=colors[orbit], linewidth=2, alpha=0.7)
                
        sns.lineplot(x=rolling_success.index, y=rolling_success, label="Success Rate", color="black", linestyle="--", linewidth=2.5)
        
        plt.title(f"Rolling Assignment & Success Rate ({title_str})")
        plt.xlabel("Simulation Time (s)")
        plt.ylabel("Percentage (%)")
        plt.ylim(0, 105)
        plt.xlim(0, 400)
        plt.legend(title="Metrics", bbox_to_anchor=(1.05, 1), loc="upper left")
        
        out_success = os.path.join(out_dir, f"400sec_rolling_with_success_{safe_name}.png")
        plt.savefig(out_success, bbox_inches="tight", dpi=400)
        plt.close()

        # ==========================================
        # PLOT 3: Composite Plot (Rolling Data + Stacked Bar on the Right)
        # ==========================================
        # Create a figure with a 1x2 grid, making the left side much wider (4:1 ratio)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={'width_ratios': [4, 1]})
        
        # --- Left Side: Line Plot ---
        for orbit in ["LEO", "MEO", "GEO"]:
            if orbit in orbit_percentages.columns:
                ax1.plot(orbit_percentages.index, orbit_percentages[orbit], label=orbit, color=colors[orbit], linewidth=2, alpha=0.7)
                
        ax1.plot(rolling_success.index, rolling_success, label="Success Rate", color="black", linestyle="--", linewidth=2.5)
        
        ax1.set_title(f"Rolling Timeline\n({title_str})")
        ax1.set_xlabel("Simulation Time (s)")
        ax1.set_ylabel("Percentage (%)")
        ax1.set_ylim(0, 105)
        ax1.set_xlim(0, 400)
        
        # --- Right Side: Stacked Bar Plot ---
        bottom = 0
        for orbit in ["LEO", "MEO", "GEO"]:
            if orbit in overall_orbit_dist:
                val = overall_orbit_dist[orbit]
                ax2.bar("Overall", val, bottom=bottom, color=colors[orbit], width=0.6)
                if val > 3.0:  # Only annotate if the block is tall enough to fit text
                    ax2.text(0, bottom + val/2, f"{val:.1f}%", ha='center', va='center', color='white', fontweight='bold')
                bottom += val
                
        ax2.set_title("Final\nDistribution")
        ax2.set_ylabel("Distribution (%)")
        ax2.set_ylim(0, 115) 
        
        bbox_props = dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=1.5, alpha=0.9)
        #ax2.text(0, 108, f"Overall Success:\n{overall_success_rate:.1f}%", 
        #         ha='center', va='center', fontsize=10, fontweight='bold', bbox=bbox_props)
        
        # Share a single legend outside the plots
        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(handles, labels, title="Metrics", bbox_to_anchor=(1.0, 0.5), loc="center left")
        
        plt.tight_layout()
        out_composite = os.path.join(out_dir, f"400sec_composite_overview_{safe_name}.png")
        plt.savefig(out_composite, bbox_inches="tight", dpi=300)
        plt.close()

        print(f"Generated 3 plots for: {safe_name}")
        plots_generated += 3

    print(f"\nDone! Generated {plots_generated} total plots in '{out_dir}'.")


if __name__ == '__main__':
    target_directory = os.path.expanduser("~/Music/dqn_256_altered/400sec")
    generate_advanced_orbit_plots(target_directory)