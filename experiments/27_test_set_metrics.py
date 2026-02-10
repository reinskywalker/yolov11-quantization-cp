"""
Generate proper test set metrics for paper validation
Compare: Nano official vs Small baseline vs Small + QAT
"""

import os
from pathlib import Path
from ultralytics import YOLO
import json

if __name__ == '__main__':
    root = Path(__file__).parent.parent

    print("="*70)
    print("GENERATING TEST SET METRICS FOR PAPER")
    print("="*70)

    data_yaml = root / 'configs' / 'dataset.yaml'
    test_images_dir = root / 'data' / 'road_damage' / 'RDD_SPLIT' / 'test' / 'images'

    print(f"\nTest images directory: {test_images_dir}")
    print(f"Number of test images: {len(list(test_images_dir.glob('*.jpg'))) + len(list(test_images_dir.glob('*.png')))}")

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
            print(f"Model not found: {model_info['path']}")
            continue
        
        try:
            model = YOLO(str(model_info['path']))
            
            print(f"Running validation on test set...")
            metrics = model.val(data=str(data_yaml), conf=0.001, split='test', device=0)
            
            results_summary[model_name] = {
                'label': model_info['label'],
                'map50': metrics.box.map50 if hasattr(metrics, 'box') else metrics.results_dict.get('metrics/mAP50(B)', None),
                'map50_95': metrics.box.map if hasattr(metrics, 'box') else metrics.results_dict.get('metrics/mAP50-95(B)', None),
                'precision': metrics.box.p if hasattr(metrics, 'box') else metrics.results_dict.get('metrics/precision(B)', None),
                'recall': metrics.box.r if hasattr(metrics, 'box') else metrics.results_dict.get('metrics/recall(B)', None),
                'raw_metrics': str(metrics.results_dict) if hasattr(metrics, 'results_dict') else str(metrics)
            }
            
            print(f"Metrics collected for {model_info['label']}")
            
        except Exception as e:
            print(f"Error validating {model_name}: {str(e)[:100]}")
            results_summary[model_name] = {'error': str(e)[:100], 'label': model_info['label']}

    output_file = root / 'artifacts' / 'test_metrics.json'
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        json.dump(results_summary, f, indent=2, default=str)

    print(f"\n{'='*70}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*70}")

    print("\nTEST SET METRICS SUMMARY")
    print("="*70)
    for model_name, metrics in results_summary.items():
        if 'error' not in metrics:
            print(f"\n{metrics.get('label', model_name)}")
            print(f"  mAP50: {metrics.get('map50', 'N/A')}")
            print(f"  mAP50-95: {metrics.get('map50_95', 'N/A')}")
            print(f"  Precision: {metrics.get('precision', 'N/A')}")
            print(f"  Recall: {metrics.get('recall', 'N/A')}")
        else:
            print(f"\n{metrics.get('label', model_name)}: ERROR")
            print(f"  {metrics.get('error', 'Unknown error')}")
