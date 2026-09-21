import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def parse_text_report(filepath):
    """Custom parser to extract task and action counts from the text report."""
    data = []
    in_service_breakdown = False
    current_task = None
    
    with open(filepath) as f:
        for line in f:
            line = line.rstrip()
            
            # Start parsing when we hit this section
            if "ACTION BREAKDOWN BY SERVICE TYPE:" in line:
                in_service_breakdown = True
                continue
                
            if in_service_breakdown:
                # Stop parsing if we hit the next section or the end separator
                if line.startswith("FAILURE ANALYSIS") or line.startswith("==="):
                    break
                    
                line_stripped = line.strip()
                if line_stripped.startswith("["):
                    # Extract task type, e.g., "[CPU_Intensive] (Total: 2015)" -> "CPU_Intensive"
                    current_task = line_stripped.split("[")[1].split("]")[0]
                elif line_stripped.startswith("-") and not line_stripped.startswith("---"):
                    # Extract action and count, e.g., "- CLIENT_LEO      : 1708     (84.8%)"
                    parts = line_stripped.split(":")
                    action = parts[0].replace("-", "").strip()
                    count_part = parts[1].split("(")[0].strip()
                    count = int(count_part)
                    data.append({"Task_Type": current_task, "Action": action, "Count": count})
    return data

def generate_stacked_bar_charts():
    rates = [2, 4, 6, 8, 10]
    models = [
        ("round_robin_orbit_breakdown", "Baseline Default"),
        ("round_robin_orbit_breakdown_10xsize", "Baseline 10x Size"),
        ("round_robin_orbit_breakdown_25xsize", "Baseline 25x Size"),
        ("round_robin_orbit_breakdown_50xsize", "Baseline 50x Size"),
        ("dqn_256_orbit_breakdown", "DQN 256 Default"),
        ("dqn_256_time-priority_orbit_breakdown", "DQN Time Priority"),
        ("dqn_256_orbit_breakdown_10xsize", "DQN 256 10x Size"),
        ("dqn_256_time-priority_orbit_breakdown_10xsize", "DQN Time Priority 10x Size"),
        ("dqn_256_orbit_breakdown_25xsize", "DQN 256 25x Size"),
        ("dqn_256_time-priority_orbit_breakdown_25xsize", "DQN Time Priority 25x Size"),
        ("dqn_256_orbit_breakdown_50xsize", "DQN 256 50x Size"),
        ("dqn_256_time-priority_orbit_breakdown_50xsize", "DQN Time Priority 50x Size"),

    ]
    
    all_data = []

    # 1. Read and aggregate data using the custom parser
    for prefix, model_name in models:
        for rate in rates:
            # Check different possible directory paths
            filenames_to_try = [
                f"orbit_breakdown/{prefix}_{rate}_reqs.csv"
            ]
            
            file_found = False
            for filename in filenames_to_try:
                if os.path.exists(filename):
                    try:
                        parsed_data = parse_text_report(filename)
                        if parsed_data:
                            df = pd.DataFrame(parsed_data)
                            df["Arrival Rate"] = rate
                            df["Model"] = model_name
                            all_data.append(df)
                            file_found = True
                            break
                    except Exception as e:
                        print(f"Error processing {filename}: {e}")
            
            if not file_found:
                print(f"Warning: Could not find valid file for {model_name} at rate {rate}")

    if not all_data:
        print("No data loaded. Check your filenames and directory structure.")
        return

    # Combine all parsed files
    combined_df = pd.concat(all_data, ignore_index=True)
    
    # Calculate percentages for the 100% stacked bars
    group_totals = combined_df.groupby(["Model", "Arrival Rate", "Task_Type"])["Count"].transform("sum")
    combined_df["Percentage"] = (combined_df["Count"] / group_totals) * 100

    # 2. Configure Plotting Layout
    sns.set_theme(style="whitegrid")
    
    unique_tasks = sorted(combined_df["Task_Type"].unique())
    models_list = [m[1] for m in models]
    
    # Consistent color mapping for all subplots
    color_map = {
        "AP_LEO (Local)": "#2ca02c",  # Green
        # 'AP_LEO': '#98df8a',          # Light Green (for Baseline variations)
        "CLIENT_LEO": "#1f77b4",      # Blue
        "FOG_MEO": "#ff7f0e",         # Orange
        "CLOUD_GEO": "#9467bd"        # Purple
    }
    
    # Create the grid
    fig, axes = plt.subplots(
        nrows=len(models_list), 
        ncols=len(unique_tasks), 
        figsize=(5 * len(unique_tasks), 5 * len(models_list)), 
        sharey=True
    )
    
    # Ensure axes is always a 2D array for easy indexing
    if len(models_list) == 1 and len(unique_tasks) == 1:
        axes = np.array([[axes]])
    elif len(models_list) == 1:
        axes = axes.reshape(1, -1)
    elif len(unique_tasks) == 1:
        axes = axes.reshape(-1, 1)

    # 3. Generate Subplots
    for i, model_name in enumerate(models_list):
        for j, task_type in enumerate(unique_tasks):
            ax = axes[i, j]
            
            # Filter data for this specific subplot
            subset = combined_df[(combined_df["Model"] == model_name) & (combined_df["Task_Type"] == task_type)]
            
            if subset.empty:
                ax.set_title(f"{model_name}\n{task_type}")
                ax.set_xticks(rates)
                continue
                
            # Pivot the dataframe so Arrival Rates are rows and Actions are columns
            pivot_df = subset.pivot(index="Arrival Rate", columns="Action", values="Percentage").fillna(0)
            
            # Ensure all defined actions exist in the pivot table so colors align properly
            for action_name in color_map:
                if action_name not in pivot_df.columns:
                    pivot_df[action_name] = 0
            
            # Reorder columns to match the color_map dictionary order exactly
            pivot_df = pivot_df[list(color_map.keys())]
            
            # Plot stacked bar
            pivot_df.plot(
                kind="bar", 
                stacked=True, 
                ax=ax, 
                color=[color_map[c] for c in pivot_df.columns], 
                width=0.8,
                legend=False # We will create a master legend
            )
            
            ax.set_title(f"{model_name}\n{task_type}")
            ax.set_xlabel("Arrival Rate (reqs/s)")
            ax.set_ylabel("Percentage (%)" if j == 0 else "")
            ax.set_ylim(0, 100)
            ax.tick_params(axis="x", rotation=0)

    # 4. Create Master Legend and Save
    os.makedirs("plots", exist_ok=True)
    
    # Create manual legend handles based on our color map
    handles = [plt.Rectangle((0,0),1,1, color=color_map[action]) for action in color_map]
    fig.legend(
        handles, 
        color_map.keys(), 
        loc="upper center", 
        bbox_to_anchor=(0.5, 1.15), 
        ncol=len(color_map), 
        title="Target Orbit",
        fontsize="large",
        title_fontsize="x-large"
    )
    
    plt.tight_layout()
    plt.savefig("plots/orbit_breakdowns/plot_orbit_breakdown_stacked.png", bbox_inches="tight", dpi=300)
    plt.close()
    
    # 5. Generate Overall Distribution Plot (Separate Figure)
    overall_df = combined_df.groupby(["Model", "Arrival Rate", "Action"])["Count"].sum().reset_index()
    overall_totals = overall_df.groupby(["Model", "Arrival Rate"])["Count"].transform("sum")
    overall_df["Percentage"] = (overall_df["Count"] / overall_totals) * 100

    fig_overall, axes_overall = plt.subplots(
        nrows=1, 
        ncols=len(models_list), 
        figsize=(5 * len(models_list), 5), 
        sharey=True
    )
    
    # Ensure axes_overall is iterable if there's only one model
    if len(models_list) == 1:
        axes_overall = [axes_overall]

    for i, model_name in enumerate(models_list):
        ax = axes_overall[i]
        
        # Filter data for this specific model
        subset = overall_df[overall_df["Model"] == model_name]
        
        if subset.empty:
            ax.set_title(f"{model_name}\nOverall")
            ax.set_xticks(rates)
            continue
            
        # Pivot the dataframe so Arrival Rates are rows and Actions are columns
        pivot_df = subset.pivot(index="Arrival Rate", columns="Action", values="Percentage").fillna(0)
        
        # Ensure all defined actions exist in the pivot table so colors align properly
        for action_name in color_map:
            if action_name not in pivot_df.columns:
                pivot_df[action_name] = 0
                
        # Reorder columns to match the color_map dictionary order exactly
        pivot_df = pivot_df[list(color_map.keys())]
        
        # Plot stacked bar
        pivot_df.plot(
            kind="bar", 
            stacked=True, 
            ax=ax, 
            color=[color_map[c] for c in pivot_df.columns], 
            width=0.8,
            legend=False
        )
        
        ax.set_title(f"{model_name} (Overall)")
        ax.set_xlabel("Arrival Rate (reqs/s)")
        if i == 0:
            ax.set_ylabel("Percentage (%)")
        ax.set_ylim(0, 100)
        ax.tick_params(axis="x", rotation=0)

    # Use the same handles and color map for the overall plot's legend
    fig_overall.legend(
        handles, 
        color_map.keys(), 
        loc="upper center", 
        bbox_to_anchor=(0.5, 1.15), 
        ncol=len(color_map), 
        title="Target Orbit",
        fontsize="large",
        title_fontsize="x-large"
    )
    
    plt.tight_layout()
    plt.savefig("plots/orbit_breakdowns/plot_orbit_breakdown_overall.png", bbox_inches="tight", dpi=300)
    plt.close()

    # 6. Generate Individual Plots for Each Model
    for model_name in models_list:
        safe_name = model_name.replace(" ", "_").lower()
        
        # --- Individual Task Breakdown ---
        fig_ind, axes_ind = plt.subplots(1, len(unique_tasks), figsize=(5 * len(unique_tasks), 5), sharey=True)
        if len(unique_tasks) == 1:
            axes_ind = [axes_ind]
            
        for j, task_type in enumerate(unique_tasks):
            ax = axes_ind[j]
            subset = combined_df[(combined_df["Model"] == model_name) & (combined_df["Task_Type"] == task_type)]
            
            if subset.empty:
                ax.set_title(f"{task_type}")
                ax.set_xticks(rates)
                continue
                
            pivot_df = subset.pivot(index="Arrival Rate", columns="Action", values="Percentage").fillna(0)
            for action_name in color_map:
                if action_name not in pivot_df.columns:
                    pivot_df[action_name] = 0
            pivot_df = pivot_df[list(color_map.keys())]
            
            pivot_df.plot(kind="bar", stacked=True, ax=ax, color=[color_map[c] for c in pivot_df.columns], width=0.8, legend=False)
            ax.set_title(f"{task_type}")
            ax.set_xlabel("Arrival Rate (reqs/s)")
            if j == 0:
                ax.set_ylabel("Percentage (%)")
            ax.set_ylim(0, 100)
            ax.tick_params(axis="x", rotation=0)

        fig_ind.legend(handles, color_map.keys(), loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=len(color_map), title="Target Orbit", fontsize="large", title_fontsize="x-large")
        plt.tight_layout()
        plt.savefig(f"plots/orbit_breakdowns/plot_orbit_breakdown_stacked_{safe_name}.png", bbox_inches="tight", dpi=300)
        plt.close(fig_ind)

        # --- Individual Overall Breakdown ---
        fig_ind_ov, ax_ind_ov = plt.subplots(figsize=(5, 5))
        subset_ov = overall_df[overall_df["Model"] == model_name]
        
        if not subset_ov.empty:
            pivot_df_ov = subset_ov.pivot(index="Arrival Rate", columns="Action", values="Percentage").fillna(0)
            for action_name in color_map:
                if action_name not in pivot_df_ov.columns:
                    pivot_df_ov[action_name] = 0
            pivot_df_ov = pivot_df_ov[list(color_map.keys())]
            
            pivot_df_ov.plot(kind="bar", stacked=True, ax=ax_ind_ov, color=[color_map[c] for c in pivot_df_ov.columns], width=0.8, legend=False)
            ax_ind_ov.set_title(f"{model_name} (Overall)")
            ax_ind_ov.set_xlabel("Arrival Rate (reqs/s)")
            ax_ind_ov.set_ylabel("Percentage (%)")
            ax_ind_ov.set_ylim(0, 100)
            ax_ind_ov.tick_params(axis="x", rotation=0)

        fig_ind_ov.legend(handles, color_map.keys(), loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=len(color_map), title="Target Orbit", fontsize="large", title_fontsize="x-large")
        plt.tight_layout()
        plt.savefig(f"plots/orbit_breakdowns/plot_orbit_breakdown_overall_{safe_name}.png", bbox_inches="tight", dpi=300)
        plt.close(fig_ind_ov)

    print("Successfully generated all combined and individual stacked bar charts")

if __name__ == "__main__":
    generate_stacked_bar_charts()