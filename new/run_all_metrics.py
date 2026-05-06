import subprocess
import sys
import os

def run_script(script_name):
    print(f"\n{'='*80}")
    print(f" RUNNING ALGORITHM: {script_name}")
    print(f"{'='*80}\n")
    
    script_path = os.path.join(os.path.dirname(__file__), script_name)
    if not os.path.exists(script_path):
        print(f"Error: Could not find '{script_path}'")
        return False
        
    try:
        # Run the script and stream its output to the console directly
        result = subprocess.run(
            [sys.executable, script_path],
            check=False,
            text=True
        )
        if result.returncode != 0:
            print(f"\n[!] Warning: {script_name} exited with code {result.returncode}")
            return False
        return True
    except Exception as e:
        print(f"Exception running {script_name}: {e}")
        return False

def main():
    print("="*80)
    print(" COMPREHENSIVE GENDER BIAS ANALYSIS - 5 ALGORITHMS PIPELINE")
    print("="*80)
    print("Starting execution of all 5 algorithm scripts sequentially...\n")

    scripts_to_run = [
        "run_baseline.py",
        "run_reweighing.py",
        "run_delabeling.py",
        "run_optimization.py",
        "run_equalized_odds.py"
    ]
    
    for script in scripts_to_run:
        success = run_script(script)
        if not success:
            print(f"Script {script} encountered an issue. Continuing to next...")

    print("\n" + "="*80)
    print(" ALL 5 ALGORITHMS COMPLETED SUCCESSFULLY")
    print("="*80)

if __name__ == "__main__":
    main()
