import glob
import os
import shutil
import subprocess
import sys

def run_batch_evaluations(base_path):
    """
    Walks through the specified directory structure, finds saved models,
    injects their path and correct parameters into the configuration, 
    runs the evaluation with --fdrl-only, executes decision analysis,
    and collects all resulting CSVs (decisions, evaluations, and detailed).
    """
    if not os.path.exists(base_path):
        print(f"Error: Directory '{base_path}' not found.")
        sys.exit(1)

    for root, dirs, files in os.walk(base_path):
        if "dqn_global.pth" in files:
            model_dir = root

            # Skip if this directory already has decision logs
            if glob.glob(os.path.join(model_dir, "fdrl_decisions_log_seed*.csv")):
                continue
            
            print(f"\n{'='*70}")
            print(f"Evaluating model in: {model_dir}")
            print(f"{'='*70}")
            
            os.makedirs("results", exist_ok=True)
            
            # Clean up old CSV files in results/ to avoid mixing results
            for old_log in glob.glob("results/*.csv"):
                os.remove(old_log)
                
            rate_val = 0.1  # fallback default
            if "2_reqs" in model_dir: rate_val = 0.5
            elif "4_reqs" in model_dir: rate_val = 0.25
            elif "6_reqs" in model_dir: rate_val = 1.0 / 6.0
            elif "8_reqs" in model_dir: rate_val = 0.125
            elif "10_reqs" in model_dir: rate_val = 0.1
            
            if "100ximage" in model_dir: suffix = "100x"
            elif "50ximage" in model_dir: suffix = "50x"
            elif "25ximage" in model_dir: suffix = "25x"
            elif "10ximage" in model_dir or "10ximagesize" in model_dir: suffix = "10x"
            else: suffix = "def"
                
            runner_script = f"""
import sys
import os
import shutil

sys.path.insert(0, os.path.abspath('.'))

shutil.copy('config/references/config_{suffix}.json5', 'config/config.json5')
shutil.copy('config/references/img_resolution_{suffix}.json5', 'config/img_resolution.json5')

from src.core import globals

if "federated_learning" not in globals.config:
    globals.config["federated_learning"] = {{}}
globals.config["federated_learning"]["model_path"] = {repr(model_dir)}

if "generate_tasks" in globals.config:
    globals.config["generate_tasks"]["arrival_time_exponential"] = {rate_val}
else:
    globals.config["generate_tasks"] = {{"arrival_time_exponential": {rate_val}}}

# Inject the required --fdrl-only flag by modifying sys.argv before the evaluation runs
sys.argv = ['evaluate_fdrl.py', '--fdrl-only']

from scripts import evaluate_fdrl
try:
    evaluate_fdrl.main()
except Exception as e:
    print(f"Evaluation failed for {{repr(model_dir)}}: {{e}}")
    sys.exit(1)
"""
            runner_file = "temp_eval_runner.py"
            with open(runner_file, "w") as f:
                f.write(runner_script.strip())
            
            try:
                subprocess.run([sys.executable, runner_file], check=True)
            except subprocess.CalledProcessError:
                print(f"Error evaluating {model_dir}. Moving to next.")
                if os.path.exists(runner_file):
                    os.remove(runner_file)
                continue
            
            # --- RUN ANALYZE_DECISIONS ---
            analyzer_script = "analyze_decisions.py" if os.path.exists("analyze_decisions.py") else "scripts/analyze_decisions.py"
            breakdown_path = os.path.join(model_dir, "breakdown.txt")
            try:
                with open(breakdown_path, "w") as bf:
                    subprocess.run(
                        [sys.executable, analyzer_script, "--type", "fdrl", "--aggregate"], 
                        stdout=bf, 
                        stderr=subprocess.STDOUT
                    )
                print(f"Saved analysis output to {breakdown_path}")
            except Exception as e:
                print(f"Failed to run analyze_decisions.py: {e}")

            # --- MOVE ALL LOGS ---
            decision_logs = glob.glob("results/fdrl_decisions_log_*.csv")
            eval_logs = glob.glob("results/fdrl_evaluation_*.csv")
            detailed_logs = glob.glob("results/fdrl_detailed_*.csv")
            
            all_logs = decision_logs + eval_logs + detailed_logs
            
            if not all_logs:
                print(f"Warning: No logs were generated for {model_dir}")
            
            for log_file in all_logs:
                filename = os.path.basename(log_file)
                dest_path = os.path.join(model_dir, filename)
                shutil.move(log_file, dest_path)
                print(f"Successfully moved {filename} -> {model_dir}")
                
            if os.path.exists(runner_file):
                os.remove(runner_file)

    print("\nBatch evaluation and log collection complete.")

if __name__ == "__main__":
    target_directory = os.path.expanduser("~/Music/dqn_256_altered")
    run_batch_evaluations(target_directory)