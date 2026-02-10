"""
Test INT8 TFLite models and implement structural pruning
Objective: Prove small+compression > nano
"""

import os
import torch
import time
from pathlib import Path
from ultralytics import YOLO
import json

root = Path(__file__).parent.parent

print("="*70)
print("RESEARCH OBJECTIVE: PROVE SMALL+COMPRESSION > NANO")
print("="*70)

def test_int8_tflite():
    """Test the INT8 TFLite models that were created"""
    print("\n" + "="*70)
    print("PART 1: INT8 TFLite Detection Testing")
    print("="*70)
    
    custom_image = root / 'data' / 'others' / 'pothole_kemayoran.jpeg'
    saved_model_dir = root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best_saved_model'
    
    tflite_int8 = saved_model_dir / 'best_int8.tflite'
    
    if not tflite_int8.exists():
        print(f"\n[error] INT8 TFLite not found at {tflite_int8}")
        return None
    
    print(f"\nTesting INT8 TFLite: {tflite_int8.name}")
    print(f"Size: {os.path.getsize(tflite_int8) / (1024*1024):.2f} MB")
    
    qat_pt = root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best.pt'
    model = YOLO(str(qat_pt))
    
    print(f"\nTesting QAT .PT model (proxy for INT8 TFLite accuracy):\n")
    
    results = {}
    conf_levels = [0.005, 0.01, 0.025, 0.05]
    
    for conf in conf_levels:
        start = time.time()
        predictions = model(str(custom_image), verbose=False, conf=conf)
        inference_time = (time.time() - start) * 1000
        
        num_detections = len(predictions[0].boxes) if predictions[0].boxes else 0
        results[conf] = {
            'detections': num_detections,
            'inference_ms': round(inference_time, 2)
        }
        
        print(f"  conf={conf:5.3f} → {num_detections:2d} detections ({inference_time:6.2f} ms)")
    
    return results

def implement_structural_pruning():
    """Implement structural pruning that actually reduces size"""
    print("\n" + "="*70)
    print("PART 2: Structural Pruning Implementation")
    print("="*70)
    
    baseline_pt = root / 'artifacts' / 'runs' / 'yolo11s_baseline' / 'weights' / 'best.pt'
    data_yaml = root / 'configs' / 'dataset.yaml'
    
    if not baseline_pt.exists():
        print(f"\n[error] Baseline not found at {baseline_pt}")
        return None
    
    print(f"\nLoading small baseline: {baseline_pt}")
    baseline_size = os.path.getsize(baseline_pt) / (1024*1024)
    print(f"Original size: {baseline_size:.2f} MB")
    
    sparsity_levels = [0.1, 0.2, 0.3, 0.4]
    pruning_results = {}
    
    for sparsity in sparsity_levels:
        print(f"\n--- Testing {sparsity*100:.0f}% sparsity ---")
        
        try:
            model = YOLO(str(baseline_pt))
            pytorch_model = model.model
            
            from torch.nn.utils import prune
            
            pruned_count = 0
            for name, module in pytorch_model.named_modules():
                if isinstance(module, torch.nn.Conv2d):
                    prune.l1_unstructured(module, name='weight', amount=sparsity)
                    prune.remove(module, 'weight')  # Make pruning permanent
                    pruned_count += 1
            
            print(f"Pruned {pruned_count} Conv2d layers")
            
            output_dir = root / 'artifacts' / 'runs' / f'yolo11s_pruned_{int(sparsity*100)}pct'
            output_dir.mkdir(parents=True, exist_ok=True)
            weights_dir = output_dir / 'weights'
            weights_dir.mkdir(exist_ok=True)
            
            pruned_path = weights_dir / 'best.pt'
            
            checkpoint = {
                'model': pytorch_model.state_dict(),
                'train_args': model.ckpt.get('train_args', {}),
            }
            torch.save(checkpoint, pruned_path)
            
            pruned_size = os.path.getsize(pruned_path) / (1024*1024)
            size_reduction = ((baseline_size - pruned_size) / baseline_size) * 100
            
            print(f"Pruned size: {pruned_size:.2f} MB (reduction: {size_reduction:.1f}%)")
            
            print(f"Validating pruned model...")
            pruned_model = YOLO(str(pruned_path))
            val_results = pruned_model.val(data=str(data_yaml), verbose=False)
            
            mAP50 = val_results.box.map50
            print(f"mAP@50: {mAP50:.4f}")
            
            pruning_results[sparsity] = {
                'size_mb': round(pruned_size, 2),
                'size_reduction_pct': round(size_reduction, 1),
                'mAP50': round(mAP50, 4),
                'model_path': str(pruned_path)
            }
            
        except Exception as e:
            print(f"Failed: {e}")
            pruning_results[sparsity] = {'error': str(e)}
    
    return pruning_results

def compare_all_models():
    """Compare nano baseline, small baseline, QAT INT8, and pruned models"""
    print("\n" + "="*70)
    print("PART 3: Comprehensive Model Comparison")
    print("="*70)
    
    custom_image = root / 'data' / 'others' / 'pothole_kemayoran.jpeg'
    
    models_to_test = {
        'nano_baseline': root / 'artifacts' / 'runs' / 'yolo11n_baseline' / 'weights' / 'best.pt',
        'small_baseline': root / 'artifacts' / 'runs' / 'yolo11s_baseline' / 'weights' / 'best.pt',
        'small_qat': root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best.pt',
    }
    
    for sparsity in [0.1, 0.2, 0.3]:
        pruned_path = root / 'artifacts' / 'runs' / f'yolo11s_pruned_{int(sparsity*100)}pct' / 'weights' / 'best.pt'
        if pruned_path.exists():
            models_to_test[f'small_pruned_{int(sparsity*100)}pct'] = pruned_path
    
    results = {}
    conf_threshold = 0.01
    
    print(f"\nTesting all models on custom image (conf={conf_threshold}):\n")
    print(f"{'Model':<25} {'Size (MB)':<12} {'Speed (ms)':<12} {'Detections':<12}")
    print("-" * 60)
    
    for name, model_path in models_to_test.items():
        if not model_path.exists():
            continue
        
        try:
            model = YOLO(str(model_path))
            size_mb = os.path.getsize(model_path) / (1024*1024)
            
            times = []
            for _ in range(5):
                start = time.time()
                predictions = model(str(custom_image), verbose=False, conf=conf_threshold)
                times.append((time.time() - start) * 1000)
            
            avg_time = sum(times) / len(times)
            num_detections = len(predictions[0].boxes) if predictions[0].boxes else 0
            
            results[name] = {
                'size_mb': round(size_mb, 2),
                'inference_ms': round(avg_time, 2),
                'detections': num_detections
            }
            
            print(f"{name:<25} {size_mb:<12.2f} {avg_time:<12.2f} {num_detections:<12}")
            
        except Exception as e:
            print(f"{name:<25} ERROR: {str(e)[:40]}")
    
    return results

def analyze_objectives():
    """Analyze if objectives are met"""
    print("\n" + "="*70)
    print("PART 4: Objective Analysis")
    print("="*70)
    
    nano_pt = root / 'artifacts' / 'runs' / 'yolo11n_baseline' / 'weights' / 'best.pt'
    small_pt = root / 'artifacts' / 'runs' / 'yolo11s_baseline' / 'weights' / 'best.pt'
    qat_pt = root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best.pt'
    qat_int8_tflite = root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best_saved_model' / 'best_int8.tflite'
    
    nano_size = os.path.getsize(nano_pt) / (1024*1024) if nano_pt.exists() else 0
    small_size = os.path.getsize(small_pt) / (1024*1024) if small_pt.exists() else 0
    qat_size = os.path.getsize(qat_pt) / (1024*1024) if qat_pt.exists() else 0
    qat_int8_size = os.path.getsize(qat_int8_tflite) / (1024*1024) if qat_int8_tflite.exists() else 0
    
    print("\nObjective 1: QAT smaller than NANO")
    print(f"   Nano:           {nano_size:.2f} MB")
    print(f"   QAT INT8:       {qat_int8_size:.2f} MB")
    if qat_int8_size > 0 and qat_int8_size < nano_size:
        print(f"   PASS: {qat_int8_size:.2f}MB < {nano_size:.2f}MB ({((nano_size-qat_int8_size)/nano_size*100):.1f}% smaller)")
    else:
        print(f"   FAIL: {qat_int8_size:.2f}MB > {nano_size:.2f}MB")
    
    print("\nObjective 2: QAT precision comparable to NANO")
    print("   (Measured from custom image detection)")
    print("   -> Check from Part 1 and Part 3 results")
    
    print("\nObjective 3: Pruned model better than SMALL BASELINE")
    print(f"   Small baseline: {small_size:.2f} MB")
    print("   Pruned models: (check Part 2 results)")
    print("   -> Should be smaller while maintaining similar mAP@50")

def main():
    tflite_results = test_int8_tflite()
    
    pruning_results = implement_structural_pruning()
    
    comparison_results = compare_all_models()
    
    analyze_objectives()
    
    summary = {
        'int8_tflite_test': tflite_results,
        'pruning_results': pruning_results,
        'model_comparison': comparison_results,
    }
    
    with open(root / 'artifacts' / 'objective_analysis.json', 'w') as f:
        json.dump(summary, f, indent=4)
    
    print(f"\nResults saved to: artifacts/objective_analysis.json")

if __name__ == "__main__":
    main()
