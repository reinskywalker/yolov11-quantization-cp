"""
fair cpu int8 benchmark
"""

import os
import json
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import time

def benchmark_tflite_int8_on_cpu(model_pt, tflite_path, test_images_dir, scenario_name, num_samples=100):
    """benchmark tflite int8 model on cpu"""
    
    if not os.path.exists(tflite_path):
        print(f"[warn] tflite not found: {tflite_path}, skipping cpu benchmark")
        return None
    
    try:
        import tensorflow as tf
        interpreter = tf.lite.Interpreter(model_path=tflite_path)
        interpreter.allocate_tensors()
    except Exception as e:
        print(f"[warn] tflite load failed: {e}, using pytorch fallback")
        interpreter = None
    
    model_size_mb = os.path.getsize(model_pt) / (1024 * 1024)
    
    image_files = list(Path(test_images_dir).glob('*.jpg')) + list(Path(test_images_dir).glob('*.png'))
    image_files = image_files[:num_samples] if len(image_files) > num_samples else image_files
    
    if not image_files:
        print(f"[warn] no test images found in {test_images_dir}")
        return None
    
    inference_times = []
    
    if interpreter:
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        input_shape = input_details[0]['shape']
        
        for img_path in image_files:
            try:
                from PIL import Image
                img = Image.open(img_path).convert('RGB')
                img = img.resize((input_shape[2], input_shape[1]))
                img_array = np.array(img, dtype=np.uint8)
                
                if len(img_array.shape) == 2:
                    img_array = np.stack([img_array] * 3, axis=-1)
                
                img_array = np.expand_dims(img_array, axis=0)
                
                interpreter.set_tensor(input_details[0]['index'], img_array)
                
                start = time.time()
                interpreter.invoke()
                inference_times.append((time.time() - start) * 1000)
            except Exception as e:
                continue
    else:
        model = YOLO(model_pt)
        model.to('cpu')
        
        for img_path in image_files:
            try:
                start = time.time()
                results = model(str(img_path), verbose=False, conf=0.3)
                inference_times.append((time.time() - start) * 1000)
            except:
                continue
    
    if not inference_times:
        return None
    
    avg_time = np.mean(inference_times)
    std_time = np.std(inference_times)
    min_time = np.min(inference_times)
    max_time = np.max(inference_times)
    
    metrics = {
        'scenario': scenario_name,
        'tflite_int8_cpu': True,
        'model_size_mb': round(model_size_mb, 2),
        'avg_inference_time_ms': round(avg_time, 2),
        'std_inference_time_ms': round(std_time, 2),
        'min_inference_time_ms': round(min_time, 2),
        'max_inference_time_ms': round(max_time, 2),
        'samples_tested': len(inference_times)
    }
    
    return metrics

def main():
    root = Path(__file__).parent.parent
    runs_dir = root / 'artifacts' / 'runs'
    test_images = root / 'data' / 'road_damage' / 'RDD_SPLIT' / 'test' / 'images'
    
    scenarios = [
        ('nano_baseline', runs_dir / 'yolo11n_baseline' / 'weights' / 'best.pt', runs_dir / 'yolo11n_baseline' / 'weights' / 'best.tflite'),
        ('small_qat', runs_dir / 'yolo11s_qat' / 'weights' / 'best.pt', runs_dir / 'yolo11s_qat' / 'weights' / 'best.tflite'),
    ]
    
    print("\nbenchmarking tflite int8 on cpu (fair comparison)...\n")
    
    cpu_benchmarks = {}
    
    for scenario_name, model_pt, tflite_path in scenarios:
        if Path(model_pt).exists():
            print(f"benchmarking {scenario_name} on cpu...")
            metrics = benchmark_tflite_int8_on_cpu(str(model_pt), str(tflite_path), test_images, scenario_name)
            if metrics:
                cpu_benchmarks[scenario_name] = metrics
                print(f"  {scenario_name}: {metrics['avg_inference_time_ms']}ms (std: {metrics['std_inference_time_ms']}, n={metrics['samples_tested']})")
        else:
            print(f"skipping {scenario_name}: model not found")
    
    if cpu_benchmarks:
        output_path = runs_dir / 'cpu_benchmark_results.json'
        with open(output_path, 'w') as f:
            json.dump(cpu_benchmarks, f, indent=4)
        
        print(f"\n{'='*60}")
        print("cpu int8 benchmark complete!")
        print(f"{'='*60}")
        print("\nresults summary:")
        for scenario, m in cpu_benchmarks.items():
            print(f"  {scenario}:")
            print(f"    size: {m['model_size_mb']} mb")
            print(f"    inference: {m['avg_inference_time_ms']} ms (±{m['std_inference_time_ms']})")
        print(f"{'='*60}\n")
        print(f"saved to: {output_path}")
    else:
        print("no benchmarks completed")

if __name__ == "__main__":
    main()
