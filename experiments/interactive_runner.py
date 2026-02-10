"""
Interactive Experiment Selector
Choose which experiments to run
"""

import subprocess
import sys
from pathlib import Path

def print_menu():
    """Display experiment menu"""
    print("\n" + "="*80)
    print("YOLOv11 Model Compression - Experiment Selector")
    print("="*80)
    print("\nAvailable Experiments:")
    print("  0. Pre-flight Check (verify setup)")
    print("  1. Baseline Training (Nano + Small)")
    print("  2. Scenario 1: QAT on Small")
    print("  3. Scenario 2: Channel Pruning on Small")
    print("  4. Scenario 3: Combined Pruning + QAT")
    print("  5. Generate Comparison Report")
    print("  6. Run ALL experiments (recommended for first time)")
    print("  q. Quit")
    print("="*80)

def run_script(script_name):
    """Execute a Python script"""
    script_path = Path(__file__).parent / script_name
    
    if not script_path.exists():
        print(f"Error: Script not found: {script_path}")
        return False
    
    try:
        print(f"\nRunning: {script_name}")
        print("-" * 80)
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=Path(__file__).parent
        )
        print("-" * 80)
        
        if result.returncode == 0:
            print(f"[ok] {script_name} completed successfully")
            return True
        else:
            print(f"[fail] {script_name} failed with code {result.returncode}")
            return False
            
    except Exception as e:
        print(f"[fail] Error running {script_name}: {e}")
        return False

def main():
    experiments = {
        '0': ('00_preflight_check.py', 'Pre-flight Check'),
        '1': ('01_baseline_training.py', 'Baseline Training'),
        '2': ('02_qat_scenario.py', 'QAT Scenario'),
        '3': ('03_pruning_scenario.py', 'Pruning Scenario'),
        '4': ('04_combined_scenario.py', 'Combined Scenario'),
        '5': ('05_compare_results.py', 'Comparison Report'),
        '6': ('run_all_experiments.py', 'All Experiments'),
    }
    
    while True:
        print_menu()
        choice = input("\nSelect experiment number (or 'q' to quit): ").strip().lower()
        
        if choice == 'q':
            print("\nExiting. Goodbye!")
            break
        
        if choice not in experiments:
            print(f"\n[fail] Invalid choice: {choice}")
            continue
        
        script_name, description = experiments[choice]
        
        print(f"\n{'='*80}")
        print(f"Starting: {description}")
        print(f"{'='*80}")
        
        confirm = input(f"\nRun {description}? (yes/no): ").strip().lower()
        if confirm not in ['yes', 'y']:
            print("Cancelled.")
            continue
        
        success = run_script(script_name)
        
        if success:
            print(f"\n[ok] {description} completed successfully!")
        else:
            print(f"\n[fail] {description} failed. Check the error messages above.")
        
        input("\nPress Enter to continue...")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Exiting...")
        sys.exit(0)
