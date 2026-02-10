"""
evaluate regional performance
"""

import os, yaml, torch, json
from ultralytics import YOLO
from pathlib import Path

def eval_on_indonesia(model_path, data_yaml, output_dir, scenario_name):
    """evaluate a model specifically on indonesia images from test set"""
    
    with open(data_yaml, 'r') as f:
        dataset_cfg = yaml.safe_load(f)
    
    data_yaml_path = Path(data_yaml)
    path_str = dataset_cfg['path']
    
    if Path(path_str).is_absolute():
        data_root = Path(path_str)
    else:
        if '..' in path_str:
            data_root = (data_yaml_path.parent.parent / 'configs' / path_str).resolve()
        else:
            data_root = (data_yaml_path.parent.parent / path_str).resolve()
    
    test_images = data_root / 'test' / 'images'
    
    indonesia_images = [f for f in test_images.glob('Indonesia_*')]
    
    if not indonesia_images:
        print(f"no indonesia images found in {test_images}")
        return None
    
    print(f"found {len(indonesia_images)} indonesia test images")
    
    model = YOLO(model_path)
    model_size = os.path.getsize(model_path) / (1024 * 1024)
    
    total_detections = 0
    images_processed = 0
    inference_times = []
    
    model.to('cuda' if torch.cuda.is_available() else 'cpu')
    
    import time
    for img_path in indonesia_images:
        start = time.time()
        results = model(str(img_path), verbose=False, conf=0.25)
        inference_time = (time.time() - start) * 1000
        inference_times.append(inference_time)
        
        detections = 0
        if results and results[0].boxes:
            detections = len(results[0].boxes)
            total_detections += detections
        
        images_processed += 1
    
    metrics = {
        'scenario': scenario_name,
        'indonesia_test_samples': images_processed,
        'model_size_mb': round(model_size, 2),
        'avg_inference_time_ms': round(sum(inference_times) / len(inference_times), 2) if inference_times else 0,
        'total_detections': total_detections,
        'avg_detections_per_image': round(total_detections / images_processed, 2) if images_processed > 0 else 0
    }
    
    print(f"  indonesia eval: {metrics['indonesia_test_samples']} samples, {metrics['avg_inference_time_ms']}ms avg, {metrics['total_detections']} total detections ({metrics['avg_detections_per_image']} per image)")
    
    return metrics

def main():
    root = Path(__file__).parent.parent
    data_yaml = root / 'configs' / 'dataset.yaml'
    out = root / 'artifacts' / 'runs'
    
    scenarios = {
        'nano_baseline': out / 'yolo11n_baseline' / 'weights' / 'best.pt',
        'small_baseline': out / 'yolo11s_baseline' / 'weights' / 'best.pt',
        'small_qat': out / 'yolo11s_qat' / 'weights' / 'best.pt',
        'small_pruned': out / 'yolo11s_pruned' / 'weights' / 'best.pt',
        'small_combined': out / 'yolo11s_combined_final' / 'weights' / 'best.pt',
    }
    
    indonesia_results = {}
    
    print("evaluating on indonesia test samples...\n")
    
    for name, model_path in scenarios.items():
        if model_path.exists():
            print(f"evaluating {name}...")
            metrics = eval_on_indonesia(str(model_path), str(data_yaml), out, name)
            if metrics:
                indonesia_results[name] = metrics
        else:
            print(f"skipping {name}: model not found")
    
    if indonesia_results:
        with open(out / 'indonesia_eval_results.json', 'w') as f:
            json.dump(indonesia_results, f, indent=4)
        print(f"\nindonesia evaluation saved to: {out / 'indonesia_eval_results.json'}")
    
    print("indonesia evaluation complete!")

if __name__ == "__main__":
    main()
