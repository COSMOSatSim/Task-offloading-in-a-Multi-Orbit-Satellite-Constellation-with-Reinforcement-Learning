import csv
import glob
import os
from collections import Counter, defaultdict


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
    service_action_counts = defaultdict(Counter)
    service_task_counts = Counter()

    try:
        with open(file_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                total_tasks += 1
                
                # Track actions (AP_LEO, CLIENT_LEO, MEO, GEO)
                action = row.get("Action", "Unknown")
                action_counts[action] += 1

                # Track action by service type
                service_type = (
                    row.get("TaskType") 
                    or row.get("Task_Type") 
                    or row.get("ServiceType") 
                    or row.get("Service_Type") 
                    or row.get("Type", "Unknown")
                )
                service_action_counts[service_type][action] += 1
                service_task_counts[service_type] += 1
                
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

    print("ACTION BREAKDOWN BY SERVICE TYPE:")
    for stype, total_stype_tasks in service_task_counts.items():
        print(f"  [{stype}] (Total: {total_stype_tasks})")
        for action, count in service_action_counts[stype].most_common():
            pct = (count / total_stype_tasks) * 100
            print(f"    - {action:<16}: {count:<5} ({pct:.1f}%)")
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

def analyze_multiple_logs(file_paths, decision_type="UNKNOWN"):
    """
    Analyze multiple decision log files and aggregate results.
    
    Args:
        file_paths: List of paths to CSV log files
        decision_type: Type of decision maker (FDRL, Greedy, or UNKNOWN)
    """
    total_tasks = 0
    accepted_tasks = 0
    action_counts = Counter()
    failure_reasons = Counter()
    service_action_counts = defaultdict(Counter)
    service_task_counts = Counter()
    file_reports = []
    
    for file_path in sorted(file_paths):
        file_total = 0
        file_accepted = 0
        file_actions = Counter()
        file_failures = Counter()
        
        try:
            with open(file_path, newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    file_total += 1
                    total_tasks += 1
                    
                    action = row.get("Action", "Unknown")
                    file_actions[action] += 1
                    action_counts[action] += 1

                    service_type = (
                        row.get("TaskType") 
                        or row.get("Task_Type") 
                        or row.get("ServiceType") 
                        or row.get("Service_Type") 
                        or row.get("Type", "Unknown")
                    )
                    service_action_counts[service_type][action] += 1
                    service_task_counts[service_type] += 1
                    
                    status = row.get("Status", "")
                    if status == "ACCEPTED":
                        file_accepted += 1
                        accepted_tasks += 1
                    elif status == "REJECTED":
                        reason = row.get("Reason", "Unknown Reason")
                        file_failures[reason] += 1
                        failure_reasons[reason] += 1
        except FileNotFoundError:
            print(f"Error: Could not find file {file_path}")
            continue
        
        if file_total > 0:
            seed_name = os.path.basename(file_path)
            file_completion = (file_accepted / file_total) * 100
            file_reports.append({
                "file": seed_name,
                "total": file_total,
                "accepted": file_accepted,
                "completion": file_completion
            })
    
    if total_tasks == 0:
        print(f"No valid data found in {decision_type} files.")
        return
    
    # Calculate aggregate metrics
    completion_rate = (accepted_tasks / total_tasks) * 100
    
    # Print aggregated report
    print("=" * 70)
    print(f"{decision_type} AGGREGATED DECISION ANALYSIS REPORT")
    print(f"Files analyzed: {len(file_paths)}")
    print("=" * 70)
    print(f"Total Tasks Evaluated : {total_tasks}")
    print(f"Overall Completion    : {completion_rate:.2f}% ({accepted_tasks}/{total_tasks})")
    print("-" * 70)
    
    print(f"ACTION DISTRIBUTION (Where did {decision_type} send tasks?):")
    for action, count in action_counts.most_common():
        percentage = (count / total_tasks) * 100
        print(f"  - {action:<18}: {count:<8} ({percentage:.1f}%)")
    print("-" * 70)
    
    print("ACTION BREAKDOWN BY SERVICE TYPE:")
    for stype, total_stype_tasks in service_task_counts.items():
        print(f"  [{stype}] (Total: {total_stype_tasks})")
        for action, count in service_action_counts[stype].most_common():
            pct = (count / total_stype_tasks) * 100
            print(f"    - {action:<16}: {count:<8} ({pct:.1f}%)")
    print("-" * 70)

    print("FAILURE ANALYSIS (Why were tasks rejected?):")
    if not failure_reasons:
        print("  - No failures recorded. Perfect completion!")
    else:
        for reason, count in failure_reasons.most_common():
            failed_total = total_tasks - accepted_tasks
            percentage = (count / failed_total) * 100 if failed_total > 0 else 0
            print(f"  - {reason:<35}: {count:<8} ({percentage:.1f}% of failures)")
    print("=" * 70)
    
    # Print per-file summary
    if len(file_reports) > 1:
        print(f"\nPER-FILE BREAKDOWN ({decision_type}):")
        print("-" * 70)
        print(f"{'Seed File':<35} {'Total':>8} {'Accepted':>10} {'Completion':>10}")
        print("-" * 70)
        for report in sorted(file_reports, key=lambda x: x["file"]):
            print(f"{report['file']:<35} {report['total']:>8} {report['accepted']:>10} {report['completion']:>9.2f}%")
        print("=" * 70)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Analyze decision logs from FDRL, Greedy, or Baseline algorithms.")
    parser.add_argument("--type", "-t", choices=["fdrl", "greedy", "baseline", "all"], default="all", 
                        help="Type of decision log to analyze (default: all)")
    parser.add_argument("--file", "-f", type=str, default=None,
                        help="Specific file path to analyze (overrides auto-detection)")
    parser.add_argument("--aggregate", "-a", action="store_true",
                        help="Aggregate results across all files (default: analyze each)")
    args = parser.parse_args()
    
    if args.file:
        # Analyze specific file
        if "fdrl" in args.file.lower():
            analyze_log(args.file, "FDRL")
        elif "greedy" in args.file.lower():
            analyze_log(args.file, "GREEDY")
        elif "baseline" in args.file.lower():
            analyze_log(args.file, "BASELINE")
        else:
            analyze_log(args.file, "UNKNOWN")
    else:
        # Auto-detect files based on type
        if args.type == "fdrl" or args.type == "all":
            fdrl_files = glob.glob("results/fdrl_decisions_log_seed*.csv")
            if fdrl_files:
                if args.aggregate:
                    analyze_multiple_logs(fdrl_files, "FDRL")
                else:
                    for f in sorted(fdrl_files):
                        analyze_log(f, "FDRL")
            else:
                print("No FDRL decision log files found in the 'results/' directory.")
        
        if args.type == "greedy" or args.type == "all":
            greedy_files = glob.glob("results/greedy_decisions_log_seed*.csv")
            if greedy_files:
                if args.aggregate:
                    analyze_multiple_logs(greedy_files, "GREEDY")
                else:
                    for f in sorted(greedy_files):
                        analyze_log(f, "GREEDY")
            else:
                print("No Greedy decision log files found in the 'results/' directory.")
        
        if args.type == "baseline" or args.type == "all":
            baseline_files = glob.glob("results/baseline_decisions_log_seed*.csv")
            if baseline_files:
                if args.aggregate:
                    analyze_multiple_logs(baseline_files, "BASELINE")
                else:
                    for f in sorted(baseline_files):
                        analyze_log(f, "BASELINE")
            else:
                print("No Baseline decision log files found in the 'results/' directory.")
        
        if args.type == "all" and not glob.glob("results/fdrl_decisions_log_seed*.csv") and not glob.glob("results/greedy_decisions_log_seed*.csv") and not glob.glob("results/baseline_decisions_log_seed*.csv"):
            print("No decision log files found in the 'results/' directory.")
