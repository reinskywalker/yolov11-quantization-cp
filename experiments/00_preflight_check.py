"""
verify setup before running experiments
"""

import sys
from pathlib import Path
import yaml

def check_dependencies():
    print("Checking dependencies...")
    
    required = {
        'torch': 'torch',
        'ultralytics': 'ultralytics', 
        'yaml': 'pyyaml',
        'pandas': 'pandas',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn'
    }
    
    missing = []
    
    for import_name, package_name in required.items():
        try:
            __import__(import_name)
            print(f"  [ok] {import_name}")
        except ImportError:
            print(f"  [fail] {import_name} - NOT FOUND (install: pip install {package_name})")
            missing.append(package_name)
    
    if missing:
        print(f"\nmissing packages. install with:")
        print(f"  pip install {' '.join(missing)}")
        print("  OR")
        print("  pip install -r requirements.txt")
        return False
    
    print("  [ok] all dependencies installed\n")
    return True

def check_weights():
    print("Checking pretrained weights...")
    project_root = Path(__file__).parent.parent
    weights_dir = project_root / 'artifacts' / 'weights'
    
    required_weights = ['yolo11n.pt', 'yolo11s.pt']
    missing = []
    
    for weight_file in required_weights:
        weight_path = weights_dir / weight_file
        if weight_path.exists():
            size_mb = weight_path.stat().st_size / (1024 * 1024)
            print(f"  [ok] {weight_file} ({size_mb:.2f} MB)")
        else:
            print(f"  [fail] {weight_file} - NOT FOUND")
            missing.append(weight_file)
    
    if missing:
        print(f"\nmissing weights: {', '.join(missing)}")
        print("Download with:")
        for weight in missing:
            print(f"  yolo task=detect mode=predict model={weight}")
        return False
    
    print("  [ok] all weights present\n")
    return True

def check_dataset():
    print("Checking dataset...")
    project_root = Path(__file__).parent.parent
    
    dataset_yaml = project_root / 'configs' / 'dataset.yaml'
    if not dataset_yaml.exists():
        print(f"  [fail] Dataset config not found: {dataset_yaml}")
        return False
    
    with open(dataset_yaml, 'r') as f:
        config = yaml.safe_load(f)
    
    dataset_path_str = config['path']
    if Path(dataset_path_str).is_absolute():
        dataset_path = Path(dataset_path_str)
    else:
        dataset_path = (project_root / dataset_path_str).resolve()

        # if err, resolve dari configs aja
        if '..' in dataset_path_str:
            dataset_path = (project_root / 'configs' / dataset_path_str).resolve()
    
    if not dataset_path.exists():
        print(f"  [fail] dataset path not found: {dataset_path}")
        return False
    
    print(f"  [ok] dataset path: {dataset_path}")
    
    splits = ['train', 'val', 'test']
    for split in splits:
        images_path = dataset_path / split / 'images'
        labels_path = dataset_path / split / 'labels'
        
        if not images_path.exists():
            print(f"  [fail] {split}/images not found")
            return False
        
        if not labels_path.exists():
            print(f"  [fail] {split}/labels not found")
            return False
        
        image_files = list(images_path.glob('*.jpg')) + list(images_path.glob('*.png'))
        label_files = list(labels_path.glob('*.txt'))
        
        print(f"  [ok] {split}: {len(image_files)} images, {len(label_files)} labels")
    
    print("  [ok] dataset structure valid\n")
    return True

def check_config_files():
    print("Checking configuration files...")
    project_root = Path(__file__).parent.parent
    configs_dir = project_root / 'configs'
    
    required_configs = [
        'dataset.yaml',
        'model_hyperparams.yaml',
        'quantization.yaml',
        'pruning.yaml'
    ]
    
    missing = []
    for config_file in required_configs:
        config_path = configs_dir / config_file
        if config_path.exists():
            print(f"  [ok] {config_file}")
        else:
            print(f"  [fail] {config_file} - NOT FOUND")
            missing.append(config_file)
    
    if missing:
        print(f"\nmissing configs: {', '.join(missing)}")
        return False
    
    print("  [ok] all configs present\n")
    return True

def check_gpu():
    """Check GPU availability"""
    print("Checking GPU...")
    try:
        import torch
        print(f"  PyTorch version: {torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
        if torch.version.cuda:
            print(f"  CUDA version: {torch.version.cuda}")
        
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"  [ok] GPU available: {gpu_name}")
            print(f"  [ok] GPU memory: {gpu_memory:.2f} GB")
            
            if gpu_memory < 4:
                print("  [warn] low GPU memory. consider reducing batch_size")
        else:
            print("  [warn] no GPU available. training will use CPU (slower)")
    except Exception as e:
        print(f"  [fail] error checking GPU: {e}")
        return False
    
    print()
    return True

def check_disk_space():
    print("Checking disk space...")
    project_root = Path(__file__).parent.parent
    
    try:
        import shutil
        stat = shutil.disk_usage(project_root)
        free_gb = stat.free / (1024**3)
        print(f"  available: {free_gb:.2f} GB")
        
        if free_gb < 20:
            print("  [warn] less than 20GB free. experiments may fill disk.")
        else:
            print("  [ok] sufficient disk space")
    except Exception as e:
        print(f"  [warn] could not check disk space: {e}")
    
    print()
    return True

def main():
    print("\n" + "="*80)
    print("YOLOv11 Model Compression - Pre-flight Check")
    print("="*80 + "\n")
    
    checks = [
        ("Dependencies", check_dependencies),
        ("Configuration Files", check_config_files),
        ("Pretrained Weights", check_weights),
        ("Dataset", check_dataset),
        ("GPU", check_gpu),
        ("Disk Space", check_disk_space)
    ]
    
    results = {}
    for name, check_func in checks:
        try:
            results[name] = check_func()
        except Exception as e:
            print(f"  [fail] Error during {name} check: {e}\n")
            results[name] = False
    
    print("="*80)
    print("SUMMARY")
    print("="*80)
    
    for name, passed in results.items():
        status = "[ok]" if passed else "[fail]"
        print(f"  {status} - {name}")
    
    print("="*80 + "\n")
    
    if all(results.values()):
        print("all checks passed! ready to run experiments.")
        print("\nto start experiments:")
        print("  python run_all.py")
    else:
        print("some checks failed. please fix the issues above before running experiments.")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
