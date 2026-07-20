import csv
import glob
import os
from collections import Counter

def analyze_log(file_path, decision_type="UNKNOWN"):
    """
    Analyze a decision log file (FDRL or Greedy).
    
    Args:
        file_path: Path to the CSV log file
        decision_type: Type of decision maker (FDRL, Greedy, or UNKNOWN)
    """
    total_tasks = 0
    accepted_tasks = 0
    action_counts = Counter()
    failure_reasons = Counter()

    try:
        with open(file_path, mode='r', newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                total_tasks += 1
                
                # Track actions (AP_LEO, CLIENT_LEO, MEO, GEO)
                action = row.get("Action", "Unknown")
                action_counts[action] += 1
                
                # Track success/failure
                status = row.get("Status", "")
                if status == "ACCEPTED":
                    accepted_tasks += 1
                elif status == "REJECTED":
                    reason = row.get("Reason", "Unknown Reason")
                    failure_reasons[reason] += 1

    except FileNotFoundError:
        print(f"Error: Could not find file {file_path}")
        return

    if total_tasks == 0:
        print(f"File {file_path} is empty or invalid.")
        return

    # Calculate metrics
    completion_rate = (accepted_tasks / total_tasks) * 100

    # Print Report
    print("=" * 50)
    print(f"{decision_type} DECISION ANALYSIS REPORT")
    print(f"File: {os.path.basename(file_path)}")
    print("=" * 50)
    print(f"Total Tasks Evaluated : {total_tasks}")
    print(f"Overall Completion    : {completion_rate:.2f}% ({accepted_tasks}/{total_tasks})")
    print("-" * 50)
    
    print(f"ACTION DISTRIBUTION (Where did {decision_type} send tasks?):")
    for action, count in action_counts.most_common():
        percentage = (count / total_tasks) * 100
        print(f"  - {action:<18}: {count:<5} ({percentage:.1f}%)")
    print("-" * 50)

    print("FAILURE ANALYSIS (Why were tasks rejected?):")
    if not failure_reasons:
        print("  - No failures recorded. Perfect completion!")
    else:
        for reason, count in failure_reasons.most_common():
            failed_total = total_tasks - accepted_tasks
            percentage = (count / failed_total) * 100 if failed_total > 0 else 0
            print(f"  - {reason:<28}: {count:<5} ({percentage:.1f}% of failures)")
    print("=" * 50)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Analyze decision logs from FDRL or Greedy algorithms.")
    parser.add_argument("--type", "-t", choices=["fdrl", "greedy", "both"], default="both", 
                        help="Type of decision log to analyze (default: both)")
    parser.add_argument("--file", "-f", type=str, default=None,
                        help="Specific file path to analyze (overrides auto-detection)")
    args = parser.parse_args()
    
    if args.file:
        # Analyze specific file
        if "fdrl" in args.file.lower():
            analyze_log(args.file, "FDRL")
        elif "greedy" in args.file.lower():
            analyze_log(args.file, "GREEDY")
        else:
            analyze_log(args.file, "UNKNOWN")
    else:
        # Auto-detect files based on type
        if args.type == "fdrl" or args.type == "both":
            fdrl_files = glob.glob('results/fdrl_decisions_log_seed*.csv')
            if fdrl_files:
                latest_fdrl = max(fdrl_files, key=os.path.getctime)
                analyze_log(latest_fdrl, "FDRL")
            else:
                print("No FDRL decision log files found in the 'results/' directory.")
        
        if args.type == "greedy" or args.type == "both":
            greedy_files = glob.glob('results/greedy_decisions_log_seed*.csv')
            if greedy_files:
                latest_greedy = max(greedy_files, key=os.path.getctime)
                analyze_log(latest_greedy, "GREEDY")
            else:
                print("No Greedy decision log files found in the 'results/' directory.")
        
        if args.type == "both" and not glob.glob('results/fdrl_decisions_log_seed*.csv') and not glob.glob('results/greedy_decisions_log_seed*.csv'):
            print("No decision log files found in the 'results/' directory.")
