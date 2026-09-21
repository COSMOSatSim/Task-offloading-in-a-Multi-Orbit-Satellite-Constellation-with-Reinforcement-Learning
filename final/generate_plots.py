import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

def generate_plots_for_config(algorithms, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rates = [2, 4, 6, 8, 10]
    metrics_list = []

    # 1. Read and aggregate data
    for prefix, label in algorithms:
        for rate in rates:
            filename = f"./data/{prefix}_{rate}_reqs.csv"
                
            try:
                df = pd.read_csv(filename)
                
                # Group by seed to calculate independent trial metrics
                for seed, group in df.groupby("seed"):
                    success_rate = group["success"].mean()
                    
                    # Filter to only successful tasks for latency and energy calculations
                    successful_tasks = group[group["success"] == 1]
                    
                    if not successful_tasks.empty:
                        avg_latency = successful_tasks["latency"].mean()
                        p95_latency = successful_tasks["latency"].quantile(0.95)
                        avg_energy = successful_tasks["energy"].mean()
                        avg_queue = successful_tasks["queue_time"].mean()
                        p95_queue = successful_tasks["queue_time"].quantile(0.95)
                    else:
                        avg_latency = np.nan
                        p95_latency = np.nan
                        avg_energy = np.nan
                        avg_queue = np.nan
                        p95_queue = np.nan
                        
                    metrics_list.append({
                        "Algorithm": label,
                        "Arrival Rate": rate,
                        "Seed": seed,
                        "Success Rate (%)": success_rate,
                        "Avg Latency": avg_latency,
                        "95th Percentile Latency": p95_latency,
                        "Avg Energy per Success": avg_energy,
                        "Avg Queue Time": avg_queue,
                        "95th Percentile Queue Time": p95_queue
                    })

            except FileNotFoundError:
                print(f"Warning: Could not find file {filename}")

    if not metrics_list:
        print("No data loaded. Check your filenames.")
        return

    metrics_df = pd.DataFrame(metrics_list)

    # 2. Configure plotting style
    # Define fixed task colors to ensure consistency across plots
    sns.set_theme(style="whitegrid")
    base_palette = {
        "DQN 256": "blue", 
        "DQN 256 10x Image": "cyan",
        "DQN 256 25x Image": "orange",
        "DQN 256 50x Image": "saddlebrown",
        "DQN 256 Time Priority": "purple",
        "DQN 256 Time Priority 10x Image": "magenta",
        "DQN 256 Time Priority 25x Image": "red",
        "DQN 256 Time Priority 50x Image": "pink",
        "Round Robin Baseline": "green",
        "Round Robin Baseline 10x Size": "lime",
        "Round Robin Baseline 25x Size": "darkgoldenrod",
        "Round Robin Baseline 50x Size": "teal",
        "CPU_Intensive": "#1f77b4",
        "CPU_and_Data_Intensive": "#ff7f0e",
        "Generic_Service": "#2ca02c",
        "Batch": "#d62728"
    }

    comparison_palette = {
        "DQN 256": "blue", 
        "DQN 256 10x Image": "cyan",
        "DQN 256 25x Image": "orange",
        "DQN 256 50x Image": "saddlebrown",
        "DQN 256 Time Priority": "purple",
        "DQN 256 Time Priority 10x Image": "magenta",
        "DQN 256 Time Priority 25x Image": "red",
        "DQN 256 Time Priority 50x Image": "pink",
        "Round Robin Baseline": "green",
        "Round Robin Baseline 10x Size": "lime",
        "Round Robin Baseline 25x Size": "darkgoldenrod",
        "Round Robin Baseline 50x Size": "teal",
        "CPU_Intensive": "#1f77b4",
        "CPU_and_Data_Intensive": "#ff7f0e",
        "Generic_Service": "#2ca02c",
        "Batch": "#d62728"
    }

    # Automatically swap to comparison palette if plotting more than one algorithm
    palette = comparison_palette if len(algorithms) > 1 else base_palette

    # 3. Generate Plots (Seaborn's lineplot automatically adds 95% CI bands when there are multiple observations per x-value)
    
    # Plot 1: Success Rate
    plt.figure(figsize=(8, 6))
    sns.lineplot(data=metrics_df, x="Arrival Rate", y="Success Rate (%)", hue="Algorithm", palette=palette, marker="o", errorbar=("ci", 95))
    plt.title("Success Rate vs Arrival Rate")
    plt.xticks(rates)
    plt.ylabel("Success Rate (%)")
    plt.xlabel("Arrival Rate (requests)")
    plt.xlim(2, 10)
    plt.ylim(bottom=0.0, top=1.0)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.savefig(f"{out_dir}/plot_success_rate.png", bbox_inches="tight", dpi=300)
    plt.close()

    # Plot 2: 95th Percentile Latency
    plt.figure(figsize=(8, 6))
    sns.lineplot(data=metrics_df, x="Arrival Rate", y="95th Percentile Latency", hue="Algorithm", palette=palette, marker="o", errorbar=("ci", 95))
    plt.title("95th Percentile Response Time vs Arrival Rate")
    plt.xticks(rates)
    plt.ylabel("95th Percentile Response Time (s)")
    plt.xlabel("Arrival Rate (requests)")
    plt.xlim(2, 10)
    plt.ylim(bottom=0.0)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.savefig(f"{out_dir}/plot_p95_response_time.png", bbox_inches="tight", dpi=300)
    plt.close()

    # Plot 3: Avg Latency
    plt.figure(figsize=(8, 6))
    sns.lineplot(data=metrics_df, x="Arrival Rate", y="Avg Latency", hue="Algorithm", palette=palette, marker="o", errorbar=("ci", 95))
    plt.title("Average Response Time vs Arrival Rate")
    plt.xticks(rates)
    plt.ylabel("Average Response Time (s)")
    plt.xlabel("Arrival Rate (requests)")
    plt.xlim(2, 10)
    plt.ylim(bottom=0.0)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.savefig(f"{out_dir}/plot_avg_response_time.png", bbox_inches="tight", dpi=300)
    plt.close()

    # Plot 4: Avg Energy
    plt.figure(figsize=(8, 6))
    sns.lineplot(data=metrics_df, x="Arrival Rate", y="Avg Energy per Success", hue="Algorithm", palette=palette, marker="o", errorbar=("ci", 95))
    plt.title("Average Energy Consumption per Success vs Arrival Rate")
    plt.xticks(rates)
    plt.ylabel("Energy per Success (J)")
    plt.xlabel("Arrival Rate (requests)")
    plt.xlim(2, 10)
    plt.ylim(bottom=0.0)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.savefig(f"{out_dir}/plot_avg_energy.png", bbox_inches="tight", dpi=300)
    plt.close()

    for rate in rates:
        df_list = []
        for prefix, label in algorithms:
            filename = f"./data/{prefix}_{rate}_reqs.csv"
            if not os.path.exists(filename):
                print(f"Error: Missing file {filename}. Skipping.")
                continue
            print(f"Loading data for {label} at {rate} reqs/s...")
            df = pd.read_csv(filename)
            df["Algorithm"] = label
            df_list.append(df)
        
        if not df_list:
            continue
            
        combined_df = pd.concat(df_list)
        success_df = combined_df[combined_df["success"] == 1]
        
        # Keep variables mapped for downstream scatterplots (5b/5c)
        df_base = df_list[0]
        df_dqn = df_list[1] if len(df_list) > 1 else df_base
        
        '''
        # Plot 5: Latency vs Energy Scatter for all request rates (Comparison)
        plt.figure(figsize=(8, 6))
        # Use hue to color code by Algorithm
        sns.scatterplot(data=success_df, x="latency", y="energy", hue="Algorithm",
                            palette=palette, 
                            alpha=0.6, edgecolor="white")
       
        plt.xscale("log")
        plt.yscale("log")

        plt.title(f"Latency vs Energy Comparison ({rate} req/s)")
        plt.xlabel("Latency (s)")
        plt.ylabel("Energy Consumption (J)")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.savefig(f"{out_dir}/plot_latency_vs_energy_{rate}_reqs_comparison.png", bbox_inches="tight", dpi=300)
        plt.close()

        # Filter successful tasks
        df_base_succ = df_base[df_base["success"] == 1]
        df_dqn_succ = df_dqn[df_dqn["success"] == 1]

        # Calculate common axis limits across both datasets
        min_lat = min(df_base_succ["latency"].min(), df_dqn_succ["latency"].min())
        max_lat = max(df_base_succ["latency"].max(), df_dqn_succ["latency"].max())
        min_eng = min(df_base_succ["energy"].min(), df_dqn_succ["energy"].min())
        max_eng = max(df_base_succ["energy"].max(), df_dqn_succ["energy"].max())

        # Plot 5b: Latency vs Energy by TASK TYPE - BASELINE
        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=df_base_succ, x="latency", y="energy", hue="task_type",
                        palette=palette, alpha=0.6, edgecolor="white")
       
        plt.xscale("log")
        plt.yscale("log")
        plt.xlim(min_lat * 0.8, max_lat * 1.2)
        plt.ylim(min_eng * 0.8, max_eng * 1.2)

        plt.title(f"Latency vs Energy by Task Type - Baseline ({rate} req/s)")
        plt.xlabel("Latency (s)")
        plt.ylabel("Energy Consumption (J)")
        plt.legend(title="Task Type", bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.savefig(f"{out_dir}/plot_latency_vs_energy_{rate}_reqs_tasktype_baseline.png", bbox_inches="tight", dpi=300)
        plt.close()

        # Plot 5c: Latency vs Energy by TASK TYPE - DQN
        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=df_dqn_succ, x="latency", y="energy", hue="task_type",
                        palette=palette, alpha=0.6, edgecolor="white")
       
        plt.xscale("log")
        plt.yscale("log")
        plt.xlim(min_lat * 0.8, max_lat * 1.2)
        plt.ylim(min_eng * 0.8, max_eng * 1.2)

        plt.title(f"Latency vs Energy by Task Type - DQN ({rate} req/s)")
        plt.xlabel("Latency (s)")
        plt.ylabel("Energy Consumption (J)")
        plt.legend(title="Task Type", bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.savefig(f"{out_dir}/plot_latency_vs_energy_{rate}_reqs_tasktype_dqn.png", bbox_inches="tight", dpi=300)
        plt.close()
        '''

        # Plot 6: Average Latency by Task Type
        # Define desired x-axis order, keeping only task types present in the data
        preferred_order = ["Generic_Service", "CPU_Intensive", "CPU_and_Data_Intensive", "Batch"]
        plot_order = [t for t in preferred_order if t in success_df["task_type"].unique()]

        # Plot 6: Average Latency by Task Type
        plt.figure(figsize=(8, 6))
        ax = sns.barplot(data=success_df, x="task_type", y="latency", hue="Algorithm", 
                    palette=palette, 
                    order=plot_order,
                    errorbar=("ci", 95), capsize=0.1)

        # Annotate latency growth for CPU_and_Data_Intensive against the 1x base
        task_types = [t.get_text() for t in ax.get_xticklabels()]
        if "CPU_and_Data_Intensive" in task_types:
            task_idx = task_types.index("CPU_and_Data_Intensive")
            num_tasks = len(task_types)
            num_hues = len(success_df["Algorithm"].unique())
            
            # Exclude legend patches by slicing only the actual bars
            actual_bars = ax.patches[:num_tasks * num_hues]
            target_bars = actual_bars[task_idx::num_tasks]
            
            # Only annotate if exactly 4 variations (1x, 10x, 25x, 50x) are being compared
            if len(target_bars) == 4:
                # Explicitly set the 1x base height from the first bar
                base_height = target_bars[0].get_height()
                
                if not np.isnan(base_height) and base_height > 0:
                    # Fixed offset (8% of the max y-axis) to clear the error bars cleanly
                    y_offset = ax.get_ylim()[1] * 0.08 
                    
                    for i in range(1, len(target_bars)):
                        bar = target_bars[i]
                        h = bar.get_height()
                        if np.isnan(h) or h <= 0:
                            continue
                            
                        multiple = h / base_height
                        bar_x = bar.get_x() + bar.get_width() / 2
                        
                        # Place text at bar height + fixed offset
                        ax.text(bar_x, h + y_offset, f"{multiple:.1f}x", 
                                ha='center', va='bottom', fontsize=9, color='black', fontweight='bold')

                # Expand the top margin slightly more so labels fit
                ax.set_ylim(top=ax.get_ylim()[1] * 1.15)

        plt.title(f"Average Latency by Task Type ({rate} req/s)")
        plt.ylabel("Latency (s)")
        plt.xlabel("Task Type")
        plt.xticks(rotation=15)
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.savefig(f"{out_dir}/plot_latency_by_tasktype_{rate}_reqs.png", bbox_inches="tight", dpi=300)
        plt.close()

        # Plot 6b: 95th Percentile Latency by Task Type
        plt.figure(figsize=(8, 6))
        ax = sns.barplot(data=success_df, x="task_type", y="latency", hue="Algorithm", 
                    palette=palette, 
                    order=plot_order,
                    estimator=lambda x: np.quantile(x, 0.95),
                    errorbar=("ci", 95), capsize=0.1)

        # Annotate latency growth for CPU_and_Data_Intensive against the 1x base
        task_types = [t.get_text() for t in ax.get_xticklabels()]
        if "CPU_and_Data_Intensive" in task_types:
            task_idx = task_types.index("CPU_and_Data_Intensive")
            num_tasks = len(task_types)
            num_hues = len(success_df["Algorithm"].unique())
            
            # Exclude legend patches by slicing only the actual bars
            actual_bars = ax.patches[:num_tasks * num_hues]
            target_bars = actual_bars[task_idx::num_tasks]
            
            # Only annotate if exactly 4 variations (1x, 10x, 25x, 50x) are being compared
            if len(target_bars) == 4:
                base_height = target_bars[0].get_height()
                
                if not np.isnan(base_height) and base_height > 0:
                    y_offset = ax.get_ylim()[1] * 0.08 
                    
                    for i in range(1, len(target_bars)):
                        bar = target_bars[i]
                        h = bar.get_height()
                        if np.isnan(h) or h <= 0:
                            continue
                            
                        multiple = h / base_height
                        bar_x = bar.get_x() + bar.get_width() / 2
                        
                        ax.text(bar_x, h + y_offset, f"{multiple:.1f}x", 
                                ha='center', va='bottom', fontsize=9, color='black', fontweight='bold')

                ax.set_ylim(top=ax.get_ylim()[1] * 1.15)

        plt.title(f"95th Percentile Latency by Task Type ({rate} req/s)")
        plt.ylabel("95th Percentile Latency (s)")
        plt.xlabel("Task Type")
        plt.xticks(rotation=15)
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.savefig(f"{out_dir}/plot_p95_latency_by_tasktype_{rate}_reqs.png", bbox_inches="tight", dpi=300)
        plt.close()

        # Plot 6c: Average energy consumption by Task Type
        plt.figure(figsize=(8, 6))
        sns.barplot(data=success_df, x="task_type", y="energy", hue="Algorithm", 
                    palette=palette, 
                    errorbar=("ci", 95), capsize=0.1)
        plt.title(f"Average Energy Consumption by Task Type ({rate} req/s)")
        plt.ylabel("Energy Consumption (J)")
        plt.xlabel("Task Type")
        plt.xticks(rotation=15)
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.savefig(f"{out_dir}/plot_energy_by_tasktype_{rate}_reqs.png", bbox_inches="tight", dpi=300)
        plt.close()

        # Plot 9: Success Rate per Task Type Comparison
        # Calculate success rate grouped by Algorithm, task_type, and seed
        task_success = combined_df.groupby(["Algorithm", "task_type", "seed"])["success"].mean().reset_index()
        task_success["Success Rate (%)"] = task_success["success"] * 100

        plt.figure(figsize=(8, 6))
        sns.barplot(
            data=task_success, 
            x="task_type", 
            y="Success Rate (%)", 
            hue="Algorithm",
            palette=palette,
            errorbar=("ci", 95), 
            capsize=0.1
        )

        plt.title(f"Success Rate by Task Type ({rate} req/s)")
        plt.xlabel("Task Type")
        plt.ylabel("Success Rate (%)")
        plt.ylim(0, 105)
        plt.legend(title="Algorithm", bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.xticks(rotation=15)
        plt.savefig(f"{out_dir}/plot_success_rate_by_tasktype_{rate}_reqs.png", bbox_inches="tight", dpi=300)
        plt.close()

        # Plot 10: Rolling Success Rate Over Time
        # Bin time into 5-second intervals to calculate success rate over the 300s duration
        combined_df["time_window"] = (combined_df["time"] // 5) * 5
        
        # Calculate mean success rate per algorithm, per seed, per time window
        rolling_success = combined_df.groupby(["Algorithm", "seed", "time_window"])["success"].mean().reset_index()
        rolling_success["Success Rate (%)"] = rolling_success["success"] * 100
        
        plt.figure(figsize=(10, 6))
        sns.lineplot(data=rolling_success, x="time_window", y="Success Rate (%)", hue="Algorithm",
                        palette=palette, errorbar=("ci", 95))
        
        plt.title(f"Rolling Success Rate Over Simulation Time ({rate} req/s)")
        plt.xlabel("Simulation Time (s)")
        plt.ylabel("Success Rate (%)")
        plt.ylim(0, 105)
        plt.xlim(0, 300)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(title="Algorithm", bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.savefig(f"{out_dir}/plot_rolling_success_time_{rate}_reqs.png", bbox_inches="tight", dpi=300)
        plt.close()

        # Plot 11: Rolling Energy Over Time
        # Bin time into 5-second intervals to calculate energy consumption over the 300s duration
        combined_df["time_window"] = (combined_df["time"] // 5) * 5
        
        # Calculate mean energy consumption per algorithm, per seed, per time window
        rolling_energy = combined_df.groupby(["Algorithm", "seed", "time_window"])["energy"].mean().reset_index()
        rolling_energy["Energy (J)"] = rolling_energy["energy"]
        
        plt.figure(figsize=(10, 6))
        sns.lineplot(data=rolling_energy, x="time_window", y="Energy (J)", hue="Algorithm",
                        palette=palette, errorbar=("ci", 95))
        
        plt.title(f"Rolling Energy Over Simulation Time ({rate} req/s)")
        plt.xlabel("Simulation Time (s)")
        plt.ylabel("Energy (J)")
        plt.ylim(0, rolling_energy["Energy (J)"].max() * 1.1)
        plt.xlim(0, 300)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(title="Algorithm", bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.savefig(f"{out_dir}/plot_rolling_energy_time_{rate}_reqs.png", bbox_inches="tight", dpi=300)
        plt.close()

    print("Successfully generated a lot of plot images in the current directory :)")

if __name__ == "__main__":
    configs = [
        # Single plots
        # ([("baseline_detailed", "Round Robin Baseline")], "plots/baseline/default"),
        # ([("baseline_detailed_10xsize", "Round Robin Baseline 10x Size")], "plots/baseline/10xsize"),
        # ([("dqn_256_detailed", "DQN 256")], "plots/dqn256/default"),
        # ([("dqn_256_time-priority_detailed", "DQN 256 Time Priority")], "plots/dqn256/time-priority"),
        # ([("dqn_256_detailed_10ximage", "DQN 256 10x Image")], "plots/dqn256/10xsize"),
        # ([("dqn_256_time-priority_detailed_10ximage", "DQN 256 Time Priority 10x Image")], "plots/dqn256/time-priority_10xsize"),
        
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

        # ALL Algorithms at once (Mega-plot)
        ([
            ("baseline_detailed", "Round Robin Baseline"), 
            ("baseline_detailed_10xsize", "Round Robin Baseline 10x Size"), 
            ("baseline_detailed_25xsize", "Round Robin Baseline 25x Size"), 
            ("baseline_detailed_50xsize", "Round Robin Baseline 50x Size"),
            ("dqn_256_detailed", "DQN 256"), 
            ("dqn_256_detailed_10ximage", "DQN 256 10x Image"), 
            ("dqn_256_detailed_25ximage", "DQN 256 25x Image"), 
            ("dqn_256_detailed_50ximage", "DQN 256 50x Image"),
            ("dqn_256_time-priority_detailed", "DQN 256 Time Priority"), 
            ("dqn_256_time-priority_detailed_10ximage", "DQN 256 Time Priority 10x Image"), 
            ("dqn_256_time-priority_detailed_25ximage", "DQN 256 Time Priority 25x Image"), 
            ("dqn_256_time-priority_detailed_50ximage", "DQN 256 Time Priority 50x Image")
        ], "comparisons/all_algorithms_mega_plot"),
    ]
    
    for algorithms, out_dir in configs:
        generate_plots_for_config(algorithms, out_dir)