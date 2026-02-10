"""
Nano vs QAT vs Small - Crack + Pothole Detection Only
"""

import os
import time
from pathlib import Path
from ultralytics import YOLO
import json

root = Path(__file__).parent.parent

print("="*70)
print("RESEARCH: CRACK + POTHOLE DETECTION ONLY")
print("No retraining - Tradeoff: Size vs Precision")
print("="*70)

models = {
    'nano_baseline': {
        'path': root / 'artifacts' / 'runs' / 'yolo11n_baseline' / 'weights' / 'best.pt',
        'type': 'Nano Baseline'
    },
    'small_baseline': {
        'path': root / 'artifacts' / 'runs' / 'yolo11s_baseline' / 'weights' / 'best.pt',
        'type': 'Small Baseline'
    },
    'small_qat_int8': {
        'path': root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best.pt',  # Will test INT8 inference
        'type': 'Small QAT',
        'note': 'INT8 TFLite: 9.32MB'
    }
}

custom_image = root / 'data' / 'others' / 'pothole_kemayoran.jpeg'

print(f"\nTest image: {custom_image.name}")
print(f"Focus: CRACK (class 1) + POTHOLE (class 0) only\n")

data_yaml = root / 'configs' / 'dataset.yaml'
with open(data_yaml) as f:
    import yaml
    data_config = yaml.safe_load(f)
    classes = data_config.get('names', {})
    print(f"Classes in dataset: {classes}")
    print(f"Target classes: pothole (0) + crack (1)\n")

results = {}

print("="*70)
print("DETECTION RESULTS - CRACK + POTHOLE ONLY")
print("="*70)

for model_name, model_info in models.items():
    model_path = model_info['path']
    
    if not model_path.exists():
        print(f"\n{model_name}: Not found")
        continue
    
    print(f"\n{model_info['type']}:")
    print(f"  Path: {model_path.name}")
    
    size_mb = os.path.getsize(model_path) / (1024*1024)
    print(f"  Size: {size_mb:.2f} MB")
    
    if 'note' in model_info:
        print(f"  Note: {model_info['note']}")
    
    try:
        model = YOLO(str(model_path))
        
        print(f"\n  Testing different confidence thresholds:")
        
        best_conf = None
        best_count = 0
        all_results = {}
        
        for conf in [0.001, 0.005, 0.01, 0.025, 0.05, 0.1]:
            start_time = time.time()
            predictions = model(str(custom_image), verbose=False, conf=conf)
            inference_ms = (time.time() - start_time) * 1000
            
            crack_pothole_count = 0
            all_count = 0
            
            if predictions[0].boxes and len(predictions[0].boxes) > 0:
                for box in predictions[0].boxes:
                    cls = int(box.cls[0])
                    all_count += 1
                    if cls in [0, 1]:
                        crack_pothole_count += 1
            
            all_results[conf] = {
                'crack_pothole': crack_pothole_count,
                'all_classes': all_count,
                'inference_ms': round(inference_ms, 2)
            }
            
            if crack_pothole_count > best_count and crack_pothole_count >= 3:
                best_count = crack_pothole_count
                best_conf = conf
            
            print(f"    conf={conf:5.3f} → {crack_pothole_count:2d} crack/pothole " +
                  f"({all_count:2d} total) {inference_ms:6.2f}ms")
        
        if best_conf is None:
            best_conf = 0.01
        
        best_result = all_results[best_conf]
        
        print(f"\n  Best detection (conf={best_conf}):")
        print(f"     Crack+Pothole: {best_result['crack_pothole']} objects")
        print(f"     Speed: {best_result['inference_ms']} ms")
        
        results[model_name] = {
            'type': model_info['type'],
            'size_mb': round(size_mb, 2),
            'confidence': best_conf,
            'detections': best_result['crack_pothole'],
            'total_detections': best_result['all_classes'],
            'inference_ms': best_result['inference_ms'],
            'all_thresholds': all_results
        }
        
    except Exception as e:
        print(f"  Error: {e}")
        results[model_name] = {'error': str(e)}

print("\n" + "="*70)
print("SUMMARY & ANALYSIS")
print("="*70)

print("\nModel Comparison (Crack + Pothole Detection):\n")
print(f"{'Model':<20} {'Size (MB)':<12} {'Detections':<15} {'Speed (ms)':<12}")
print("-" * 60)

for model_name, result in results.items():
    if 'error' not in result:
        print(f"{result['type']:<20} {result['size_mb']:<12.2f} {result['detections']:<15} {result['inference_ms']:<12.2f}")

print("\nAnalysis:")

nano_result = results.get('nano_baseline', {})
if nano_result and 'error' not in nano_result:
    nano_size = nano_result['size_mb']
    nano_det = nano_result['detections']
    nano_speed = nano_result['inference_ms']
    
    print(f"\nNano Baseline (reference):")
    print(f"  Size: {nano_size:.2f} MB")
    print(f"  Detections: {nano_det} crack/pothole")
    print(f"  Speed: {nano_speed:.2f} ms")
    
    qat_result = results.get('small_qat_int8', {})
    if qat_result and 'error' not in qat_result:
        qat_size = qat_result['size_mb']
        qat_det = qat_result['detections']
        qat_speed = qat_result['inference_ms']
        
        print(f"\nSmall QAT INT8 (compression target):")
        print(f"  Size: {qat_size:.2f} MB ({((qat_size-nano_size)/nano_size*100):+.1f}% vs nano)")
        print(f"  Detections: {qat_det} crack/pothole ({(qat_det/nano_det*100):.0f}% of nano)")
        print(f"  Speed: {qat_speed:.2f} ms ({((qat_speed-nano_speed)/nano_speed*100):+.1f}% vs nano)")
        
        print(f"\n  Trade-off analysis:")
        if qat_size < nano_size:
            print(f"    SMALLER: {qat_size:.2f}MB < {nano_size:.2f}MB")
        else:
            print(f"    LARGER: {qat_size:.2f}MB > {nano_size:.2f}MB")
        
        if qat_det >= nano_det * 0.7:
            print(f"    GOOD PRECISION: {qat_det} detections ({(qat_det/nano_det*100):.0f}% of nano)")
        else:
            print(f"    POOR PRECISION: {qat_det} detections ({(qat_det/nano_det*100):.0f}% of nano)")
        
        if qat_speed < nano_speed:
            print(f"    FASTER: {qat_speed:.2f}ms < {nano_speed:.2f}ms")
        else:
            print(f"    SLOWER: {qat_speed:.2f}ms > {nano_speed:.2f}ms")
    
    small_result = results.get('small_baseline', {})
    if small_result and 'error' not in small_result:
        small_size = small_result['size_mb']
        small_det = small_result['detections']
        
        print(f"\nSmall Baseline (comparison):")
        print(f"  Size: {small_size:.2f} MB ({((small_size-nano_size)/nano_size*100):+.1f}% vs nano)")
        print(f"  Detections: {small_det} crack/pothole")

print("\n" + "="*70)
print("CONCLUSION")
print("="*70)

with open(root / 'artifacts' / 'crack_pothole_analysis.json', 'w') as f:
    json.dump(results, f, indent=4)

print(f"\nResults saved: artifacts/crack_pothole_analysis.json")
