"""
run experiments in order with optional pipeline steps selection
usage: python run_all.py [step1 step2 step3 ...]
steps: 0=baselines, 1=qat, 2=pruning, 3=combined, 4=indonesia, 5=cpu_benchmark, 6=structural_pruning, 7=visualize
example: python run_all.py 5 6 7  (runs only cpu benchmark, structural pruning, and visualize)
"""

import subprocess, sys, time
from pathlib import Path

EXPERIMENTS = [
    '01_train_baselines.py',
    '02_scenario_qat.py',
    '03_scenario_pruning.py',
    '04_scenario_combined.py',
    '05_eval_indonesia.py',
    '06_benchmark_tflite_cpu.py',
    '07_structural_pruning.py',
    'visualize_results.py'
]

def run(script):
    print(f"\n{'='*60}\nrunning {script}\n{'='*60}")
    start = time.time()
    try:
        subprocess.run([sys.executable, script], cwd=Path(__file__).parent, check=True)
        elapsed = (time.time() - start) / 60
        print(f"[ok] {script} done ({elapsed:.1f} min)")
        return True
    except:
        print(f"[fail] {script} failed")
        return False

def run_pipeline(steps=None):
    """
    run pipeline steps
    steps: list of indices (0-7) or None for all steps
    """
    
    if steps is None:
        experiments_to_run = EXPERIMENTS
    else:
        experiments_to_run = [EXPERIMENTS[i] for i in steps if 0 <= i < len(EXPERIMENTS)]
    
    if not experiments_to_run:
        print("no valid steps selected")
        return
    
    print("selected experiments:")
    for i, exp in enumerate(experiments_to_run):
        print(f"  {i+1}. {exp}")
    print()
    
    input("press enter to continue...")
    
    total_start = time.time()
    results = {}
    
    for exp in experiments_to_run:
        ok = run(exp)
        results[exp] = ok
        if not ok:
            print(f"\nfailed at {exp}")
            break
    
    total = (time.time() - total_start) / 3600
    
    print(f"\n{'='*60}")
    print("summary")
    print(f"{'='*60}")
    for exp, ok in results.items():
        print(f"  {'[ok]' if ok else '[fail]'} {exp}")
    print(f"\ntotal time: {total:.2f} hours")
    print(f"{'='*60}\n")
    
    if all(results.values()):
        print("all selected experiments complete!")

def main():
    if len(sys.argv) > 1:
        try:
            steps = [int(arg) for arg in sys.argv[1:]]
            print(f"running selected steps: {steps}\n")
            run_pipeline(steps=steps)
        except ValueError:
            print("invalid arguments. usage: python run_all.py [step1 step2 ...]")
            print("\nsteps:")
            for i, exp in enumerate(EXPERIMENTS):
                print(f"  {i}: {exp}")
    else:
        print("starting all experiments...")
        print("this will take several hours\n")
        run_pipeline()

if __name__ == "__main__":
    main()
