"""
check indonesia retraining status and test when complete
"""

from pathlib import Path
import os

def check_training_status():
    root = Path(__file__).parent.parent
    runs = root / 'artifacts' / 'runs'
    
    models = [
        'nano_indonesia_retrained',
        'nano_indonesia_retrained2',
        'small_indonesia_retrained', 
        'small_indonesia_retrained2',
        'small_qat_indonesia_retrained',
        'small_qat_indonesia_retrained2'
    ]
    
    print("="*70)
    print("INDONESIA RETRAINING STATUS")
    print("="*70)
    
    for model_name in models:
        model_dir = runs / model_name
        if not model_dir.exists():
            print(f"\n{model_name}: [not found]")
            continue
        
        weights_dir = model_dir / 'weights'
        best_pt = weights_dir / 'best.pt' if weights_dir.exists() else None
        
        if best_pt and best_pt.exists():
            size_mb = os.path.getsize(best_pt) / (1024 * 1024)
            print(f"\n{model_name}:")
            print(f"COMPLETE")
            print(f"  size: {size_mb:.2f} MB")
            print(f"  path: {best_pt}")
        else:
            files = list(model_dir.glob('**/*'))
            print(f"\n{model_name}:")
            print(f"INCOMPLETE or FAILED")
            print(f"  files in directory: {len(files)}")
    
    print("\n" + "="*70)
    print("CURRENT ISSUE")
    print("="*70)

if __name__ == "__main__":
    check_training_status()
