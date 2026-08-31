import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def generate_plots():
    rates = [2, 4, 6, 8, 10]
    metrics_list = []
    
    algorithms = [
        ("baseline", "Round Robin Baseline"),
        ("dqn_256", "DQN 256")
    ]

    # 1. Read and aggregate data
    for prefix, label in algorithms:
        for rate in rates:
            filename = f"./data/{prefix}_detailed_{rate}_reqs.csv"
                
            try:
                df = pd.read_csv(filename)
                
                # Group by seed to calculate independent trial metrics
                for seed, group in df.groupby('seed'):
                    success_rate = group['success'].mean()
                    
                    # Filter to only successful tasks for latency and energy calculations
                    successful_tasks = group[group['success'] == 1]
                    
                    if not successful_tasks.empty:
                        avg_latency = successful_tasks['latency'].mean()
                        p95_latency = successful_tasks['latency'].quantile(0.95)
                        avg_energy = successful_tasks['energy'].mean()
                    else:
                        avg_latency = np.nan
                        p95_latency = np.nan
                        avg_energy = np.nan
                        
                    metrics_list.append({
                        'Algorithm': label,
                        'Arrival Rate': rate,
                        'Seed': seed,
                        'Success Rate (%)': success_rate,
                        'Avg Latency': avg_latency,
                        '95th Percentile Latency': p95_latency,
                        'Avg Energy per Success': avg_energy
                    })
            except FileNotFoundError:
                print(f"Warning: Could not find file {filename}")

    if not metrics_list:
        print("No data loaded. Check your filenames.")
        return

    metrics_df = pd.DataFrame(metrics_list)

    # 2. Configure plotting style
    sns.set_theme(style="whitegrid")
    palette = {'DQN 256': 'blue', 'Round Robin Baseline': 'green'}
    
    # 3. Generate Plots (Seaborn's lineplot automatically adds 95% CI bands when there are multiple observations per x-value)
    
    # Plot 1: Success Rate
    plt.figure(figsize=(8, 6))
    sns.lineplot(data=metrics_df, x='Arrival Rate', y='Success Rate (%)', hue='Algorithm', palette=palette, marker='o', errorbar=('ci', 95))
    plt.title('Success Rate vs Arrival Rate')
    plt.xticks(rates)
    plt.ylabel('Success Rate (%)')
    plt.xlabel('Arrival Rate (requests)')
    plt.xlim(2, 10)
    plt.ylim(bottom=0.0, top=1.0)
    plt.savefig('plots/plot_success_rate.png', bbox_inches='tight', dpi=300)
    plt.close()

    # Plot 2: 95th Percentile Latency
    plt.figure(figsize=(8, 6))
    sns.lineplot(data=metrics_df, x='Arrival Rate', y='95th Percentile Latency', hue='Algorithm', palette=palette, marker='o', errorbar=('ci', 95))
    plt.title('95th Percentile Response Time vs Arrival Rate')
    plt.xticks(rates)
    plt.ylabel('95th Percentile Response Time (s)')
    plt.xlabel('Arrival Rate (requests)')
    plt.xlim(2, 10)
    plt.ylim(bottom=0.0)
    plt.savefig('plots/plot_p95_response_time.png', bbox_inches='tight', dpi=300)
    plt.close()

    # Plot 3: Avg Latency
    plt.figure(figsize=(8, 6))
    sns.lineplot(data=metrics_df, x='Arrival Rate', y='Avg Latency', hue='Algorithm', palette=palette, marker='o', errorbar=('ci', 95))
    plt.title('Average Response Time vs Arrival Rate')
    plt.xticks(rates)
    plt.ylabel('Average Response Time (s)')
    plt.xlabel('Arrival Rate (requests)')
    plt.xlim(2, 10)
    plt.ylim(bottom=0.0)
    plt.savefig('plots/plot_avg_response_time.png', bbox_inches='tight', dpi=300)
    plt.close()

    # Plot 4: Avg Energy
    plt.figure(figsize=(8, 6))
    sns.lineplot(data=metrics_df, x='Arrival Rate', y='Avg Energy per Success', hue='Algorithm', palette=palette, marker='o', errorbar=('ci', 95))
    plt.title('Average Energy Consumption per Success vs Arrival Rate')
    plt.xticks(rates)
    plt.ylabel('Energy per Success (J)')
    plt.xlabel('Arrival Rate (requests)')
    plt.xlim(2, 10)
    plt.ylim(bottom=0.0)
    plt.savefig('plots/plot_avg_energy.png', bbox_inches='tight', dpi=300)
    plt.close()

    # Plot 5: Latency vs Energy Scatter for all request rates (Comparison)
    for rate in rates:
        # Load and label DQN data
        df_dqn = pd.read_csv(f"./data/dqn_256_detailed_{rate}_reqs.csv")
        df_dqn['Algorithm'] = 'DQN 256'
        
        # Load and label Round Robin data
        df_base = pd.read_csv(f"./data/baseline_detailed_{rate}_reqs.csv")
        df_base['Algorithm'] = 'Round Robin Baseline'
        
        # Combine and filter for successful tasks
        combined_df = pd.concat([df_dqn, df_base])
        success_df = combined_df[combined_df['success'] == 1]
        
        plt.figure(figsize=(8, 6))
        # Use hue to color code by Algorithm
        sns.scatterplot(data=success_df, x='latency', y='energy', hue='Algorithm',
                            palette={'DQN 256': 'blue', 'Round Robin Baseline': 'green'}, 
                            alpha=0.6, edgecolor='white')
       
        plt.xscale('log')
        plt.yscale('log')

        plt.title(f'Latency vs Energy Comparison ({rate} req/s)')
        plt.xlabel('Latency (s)')
        plt.ylabel('Energy Consumption (J)')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.savefig(f'plots/plot_latency_vs_energy_{rate}_reqs_comparison.png', bbox_inches='tight', dpi=300)
        plt.close()

    print("Successfully generated 5 plot images in the current directory.")

if __name__ == "__main__":
    generate_plots()