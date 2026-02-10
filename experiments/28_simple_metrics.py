"""
Simple metrics collection - run inference on test images directly
No dataset.yaml validation needed
"""

import os
from pathlib import Path
from ultralytics import YOLO
import json
import time
from tqdm import tqdm

if __name__ == '__main__':
    root = Path(__file__).parent.parent

    print("="*70)
    print("COLLECTING INFERENCE METRICS ON TEST SET")
    print("="*70)

    test_images_dir = root / 'data' / 'road_damage' / 'RDD_SPLIT' / 'test' / 'images'
    test_images = list(test_images_dir.glob('*.jpg')) + list(test_images_dir.glob('*.png'))

    print(f"\nTest images directory: {test_images_dir}")
    print(f"Number of test images: {len(test_images)}")

    models_to_test = {
        'nano_official': {
            'path': root / 'artifacts' / 'weights' / 'yolo11n.pt',
            'label': 'YOLOv11-Nano Official'
        },
        'small_baseline': {
            'path': root / 'artifacts' / 'runs' / 'yolo11s_baseline' / 'weights' / 'best.pt',
            'label': 'YOLOv11-Small Baseline'
        },
        'small_qat': {
            'path': root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best.pt',
            'label': 'YOLOv11-Small + QAT'
        }
    }

    results_summary = {}

    for model_name, model_info in models_to_test.items():
        print(f"\n{'-'*70}")
        print(f"Testing: {model_info['label']}")
        print(f"Path: {model_info['path']}")
        
        if not model_info['path'].exists():
            print(f"⚠️  Model not found: {model_info['path']}")
            results_summary[model_name] = {'error': 'Model file not found', 'label': model_info['label']}
            continue
        
        try:
            model = YOLO(str(model_info['path']))
            
            print(f"Running inference on {len(test_images)} test images...")
            
            total_detections = 0
            total_time = 0
            image_count = 0
            
            for img_path in tqdm(test_images, desc=f"Processing {model_name}"):
                try:
                    start_time = time.time()
                    results = model(str(img_path), conf=0.001, verbose=False)
                    inference_time = (time.time() - start_time) * 1000  # ms
                    
                    if results and len(results) > 0:
                        num_dets = len(results[0].boxes) if hasattr(results[0], 'boxes') else 0
                        total_detections += num_dets
                    
                    total_time += inference_time
                    image_count += 1
                    
                except Exception as e:
                    print(f"  Error on {img_path.name}: {str(e)[:50]}")
                    continue
            
            avg_inference_time = total_time / image_count if image_count > 0 else 0
            avg_detections_per_image = total_detections / image_count if image_count > 0 else 0
            
            results_summary[model_name] = {
                'label': model_info['label'],
                'total_detections': total_detections,
                'images_tested': image_count,
                'avg_detections_per_image': round(avg_detections_per_image, 2),
                'avg_inference_time_ms': round(avg_inference_time, 2),
                'total_inference_time_s': round(total_time / 1000, 2)
            }
            
            print(f"Metrics collected for {model_info['label']}")
            print(f"   Total detections: {total_detections}")
            print(f"   Avg per image: {avg_detections_per_image:.2f}")
            print(f"   Avg inference time: {avg_inference_time:.2f}ms")
            
        except Exception as e:
            print(f"Error testing {model_name}: {str(e)[:100]}")
            results_summary[model_name] = {'error': str(e)[:100], 'label': model_info['label']}

    output_file = root / 'artifacts' / 'test_metrics.json'
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        json.dump(results_summary, f, indent=2)

    print(f"\n{'='*70}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*70}")

    print("\nINFERENCE METRICS SUMMARY")
    print("="*70)
    for model_name, metrics in results_summary.items():
        if 'error' not in metrics:
            print(f"\n{metrics.get('label', model_name)}")
            print(f"  Total detections: {metrics.get('total_detections', 'N/A')}")
            print(f"  Images tested: {metrics.get('images_tested', 'N/A')}")
            print(f"  Avg detections/image: {metrics.get('avg_detections_per_image', 'N/A')}")
            print(f"  Avg inference time: {metrics.get('avg_inference_time_ms', 'N/A')} ms")
            print(f"  Total inference time: {metrics.get('total_inference_time_s', 'N/A')} s")
        else:
            print(f"\n{metrics.get('label', model_name)}: ERROR")
            print(f"  {metrics.get('error', 'Unknown error')}")

    print(f"\n{'='*70}")
    print("Metrics collection complete")
