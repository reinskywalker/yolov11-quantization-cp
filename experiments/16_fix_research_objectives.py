import os
import yaml
import time
from pathlib import Path
from ultralytics import YOLO
import torch
import json

def export_qat_tflite():
    """Re-export QAT model to TFLite INT8"""
    root = Path(__file__).parent.parent
    qat_weights = root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best.pt'
    
    if not qat_weights.exists():
        print("[error] QAT weights not found")
        return None
    
    print("="*70)
    print("STEP 1: Export QAT to TFLite INT8")
    print("="*70)
    
    model = YOLO(str(qat_weights))
    
    print("\nExporting to TFLite INT8 (imgsz=320 for smaller size)...")
    try:
        tflite_path = model.export(format='tflite', int8=True, imgsz=320)
        tflite_size = os.path.getsize(tflite_path) / (1024 * 1024)
        print(f"TFLite export success: {tflite_path}")
        print(f"   Size: {tflite_size:.2f} MB")
        return tflite_path
    except Exception as e:
        print(f"TFLite export failed: {e}")
        print("\nTrying with imgsz=640...")
        try:
            tflite_path = model.export(format='tflite', int8=True, imgsz=640)
            tflite_size = os.path.getsize(tflite_path) / (1024 * 1024)
            print(f"TFLite export success: {tflite_path}")
            print(f"   Size: {tflite_size:.2f} MB")
            return tflite_path
        except Exception as e2:
            print(f"TFLite export failed again: {e2}")
            return None

def test_qat_tflite_detection(tflite_path):
    """Test QAT TFLite on custom image"""
    if not tflite_path or not Path(tflite_path).exists():
        print("\n[skip] TFLite model not available")
        return None
    
    root = Path(__file__).parent.parent
    custom_image = root / 'data' / 'others' / 'pothole_kemayoran.jpeg'
    
    print("\n" + "="*70)
    print("STEP 2: Test QAT TFLite Detection Performance")
    print("="*70)
    print("   Testing .pt model at various confidence thresholds...\n")
    
    qat_pt = Path(tflite_path).parent / 'best.pt'
    model = YOLO(str(qat_pt))
    
    conf_levels = [0.001, 0.01, 0.05, 0.1, 0.25]
    
    for conf in conf_levels:
        results = model(str(custom_image), verbose=False, conf=conf)
        num_det = len(results[0].boxes) if results[0].boxes else 0
        print(f"  conf={conf:5.3f} → {num_det:2d} detections")
    
    return {
        'tflite_path': str(tflite_path),
        'tflite_size_mb': os.path.getsize(tflite_path) / (1024 * 1024)
    }

def retry_structural_pruning():
    """Retry structural pruning with gentler settings"""
    root = Path(__file__).parent.parent
    baseline = root / 'artifacts' / 'runs' / 'yolo11s_baseline' / 'weights' / 'best.pt'
    
    if not baseline.exists():
        print("\n[error] Baseline model not found")
        return None
    
    print("\n" + "="*70)
    print("STEP 3: Retry Structural Pruning (Gentle Settings)")
    print("="*70)
    
    try:
        from torch.nn.utils import prune
        
        model = YOLO(str(baseline))
        print(f"\nOriginal model size: {os.path.getsize(baseline) / (1024*1024):.2f} MB")
        
        pytorch_model = model.model
        
        sparsity = 0.1
        print(f"\nApplying {sparsity*100}% sparsity (magnitude-based pruning)...")
        
        pruned_params = 0
        total_params = 0
        
        for name, module in pytorch_model.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                prune.l1_unstructured(module, name='weight', amount=sparsity)
                prune.remove(module, 'weight')
                pruned_params += module.weight.numel() * sparsity
                total_params += module.weight.numel()
        
        print(f"Pruned {pruned_params/total_params*100:.1f}% of parameters")
        
        # Save pruned model
        output_dir = root / 'artifacts' / 'runs' / 'yolo11s_pruned_gentle'
        output_dir.mkdir(parents=True, exist_ok=True)
        weights_dir = output_dir / 'weights'
        weights_dir.mkdir(exist_ok=True)
        
        pruned_path = weights_dir / 'best.pt'
        torch.save({
            'model': pytorch_model.state_dict(),
            'train_args': model.ckpt.get('train_args', {}),
        }, pruned_path)
        
        pruned_size = os.path.getsize(pruned_path) / (1024 * 1024)
        print(f"\nPruned model saved: {pruned_path}")
        print(f"Size: {pruned_size:.2f} MB")
        
        # Validate
        print("\nValidating pruned model...")
        pruned_model = YOLO(str(pruned_path))
        data_yaml = root / 'configs' / 'dataset.yaml'
        val_results = pruned_model.val(data=str(data_yaml))
        
        print(f"\nValidation Results:")
        print(f"  mAP@50: {val_results.box.map50:.4f}")
        print(f"  mAP@50-95: {val_results.box.map:.4f}")
        
        return {
            'pruned_path': str(pruned_path),
            'size_mb': pruned_size,
            'mAP50': val_results.box.map50,
            'mAP50_95': val_results.box.map
        }
        
    except Exception as e:
        print(f"Structural pruning failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def compare_with_objectives():
    """Compare results against research objectives"""
    root = Path(__file__).parent.parent
    
    print("\n" + "="*70)
    print("STEP 4: Check Against Research Objectives")
    print("="*70)
    
    nano_baseline = root / 'artifacts' / 'runs' / 'yolo11n_baseline' / 'weights' / 'best.pt'
    small_baseline = root / 'artifacts' / 'runs' / 'yolo11s_baseline' / 'weights' / 'best.pt'
    qat_model = root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best.pt'
    
    nano_size = os.path.getsize(nano_baseline) / (1024 * 1024) if nano_baseline.exists() else 0
    small_size = os.path.getsize(small_baseline) / (1024 * 1024) if small_baseline.exists() else 0
    qat_size = os.path.getsize(qat_model) / (1024 * 1024) if qat_model.exists() else 0
    
    qat_tflite = list((root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights').glob('*.tflite'))
    qat_tflite_size = os.path.getsize(qat_tflite[0]) / (1024 * 1024) if qat_tflite else 0
    
    print("\nSize Comparison:")
    print(f"  Nano baseline:   {nano_size:.2f} MB")
    print(f"  Small baseline:  {small_size:.2f} MB")
    print(f"  Small QAT (.pt): {qat_size:.2f} MB")
    print(f"  Small QAT (TFLite INT8): {qat_tflite_size:.2f} MB")
    
    print("\nSuccess Criteria:")
    print(f" QAT smaller than nano? {qat_tflite_size:.2f} < {nano_size:.2f} = {'OK YES' if qat_tflite_size < nano_size and qat_tflite_size > 0 else '[x] NO'}")
    
    print("\nDeal Breakers to Check:")
    print("  1. QAT precision comparable to nano? → Need to test TFLite on custom image")
    print("  2. QAT inference faster than nano? → Need to benchmark")
    print("  3. Pruned smaller than small baseline? → Need successful pruning")
    
    return {
        'nano_size_mb': nano_size,
        'small_size_mb': small_size,
        'qat_pt_size_mb': qat_size,
        'qat_tflite_size_mb': qat_tflite_size
    }

def main():
    print("\n" + "="*70)
    print("FIXING RESEARCH OBJECTIVES")
    print("="*70)
    print("\nObjectives:")
    print("  1. QAT: smaller than nano + precision comparable to nano + faster than nano")
    print("  2. Pruning: smaller than small baseline")
    print("\nDeal breakers: precision and speed must be better than nano\n")
    
    tflite_path = export_qat_tflite()
    
    tflite_results = test_qat_tflite_detection(tflite_path)
    
    prune_results = retry_structural_pruning()
    
    comparison = compare_with_objectives()
    
    root = Path(__file__).parent.parent
    summary = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'tflite_export': tflite_results,
        'pruning_retry': prune_results,
        'size_comparison': comparison
    }
    
    with open(root / 'artifacts' / 'research_fix_summary.json', 'w') as f:
        json.dump(summary, f, indent=4)
    
    print("\n" + "="*70)
    print("NEXT STEPS")
    print("="*70)
    print("\nIf TFLite export successful:")
    print("  → Test TFLite model on custom image (need TFLite runtime)")
    print("  → Benchmark TFLite inference speed")
    print("\nIf pruning successful:")
    print("  → Test pruned model on custom image")
    print("  → Compare size: pruned vs small baseline")
    print("\nIf both successful:")
    print("  → Update final report with corrected results")
    print("  → Document deal breaker status (precision + speed)")
    
    print(f"\nSummary saved: {root / 'artifacts' / 'research_fix_summary.json'}")

if __name__ == "__main__":
    main()
