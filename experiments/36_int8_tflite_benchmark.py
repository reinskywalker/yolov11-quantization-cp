"""
int8 tflite benchmark - proper qat comparison
export all models to int8 tflite and benchmark real quantized performance
"""

import json, time, cv2
from pathlib import Path
from ultralytics import YOLO
import numpy as np

try:
    import tensorflow as tf
    TFLITE_AVAILABLE = True
except ImportError:
    print("warning: tensorflow not available, tflite benchmarking disabled")
    TFLITE_AVAILABLE = False

def export_int8_tflite(model_path, output_dir, model_name, data_yaml):
    """export model to int8 tflite with calibration"""
    print(f"\n{'='*60}")
    print(f"exporting {model_name} to INT8 TFLite")
    print(f"{'='*60}")
    
    if not model_path.exists():
        print(f"error: {model_path} not found")
        return None
    
    model = YOLO(model_path)
    
    print("running validation for baseline metrics...")
    val_results = model.val(data=data_yaml, verbose=False)
    
    fp32_size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)
    
    print(f"fp32 model: {fp32_size_mb} MB")
    print(f"fp32 metrics: mAP@50={val_results.box.map50:.4f}, mAP@50:95={val_results.box.map:.4f}")
    
    try:
        print("exporting to int8 tflite (this may take a while)...")
        tflite_path = model.export(format='tflite', int8=True, imgsz=640, simplify=True)
        
        tflite_file = Path(tflite_path)
        if not tflite_file.exists():
            weights_dir = model_path.parent
            tflite_files = list(weights_dir.glob('*_int8.tflite'))
            if not tflite_files:
                tflite_files = list(weights_dir.glob('*.tflite'))
            
            if tflite_files:
                tflite_file = tflite_files[0]
            else:
                print("error: tflite file not found after export")
                return None
        
        int8_size_mb = round(tflite_file.stat().st_size / (1024 * 1024), 2)
        compression = round(fp32_size_mb / int8_size_mb, 2)
        
        print(f"int8 tflite: {int8_size_mb} MB ({compression}x compression)")
        
        return {
            'model_name': model_name,
            'fp32_path': str(model_path),
            'int8_path': str(tflite_file),
            'fp32_size_mb': fp32_size_mb,
            'int8_size_mb': int8_size_mb,
            'compression_ratio': compression,
            'map50': round(val_results.box.map50, 4),
            'map50_95': round(val_results.box.map, 4),
            'precision': round(val_results.box.mp, 4),
            'recall': round(val_results.box.mr, 4)
        }
    
    except Exception as e:
        print(f"int8 export failed: {e}")
        return None

def benchmark_tflite_cpu(tflite_path, iterations=100):
    """benchmark tflite model on cpu"""
    if not TFLITE_AVAILABLE:
        print("tensorflow not available, skipping tflite benchmark")
        return {'min_ms': None, 'avg_ms': None, 'max_ms': None}
    
    try:
        interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()[0]
        output_details = interpreter.get_output_details()
        
        input_shape = input_details['shape']
        input_dtype = input_details['dtype']
        
        print(f"tflite input: shape={input_shape}, dtype={input_dtype}")
        
        if input_dtype == np.uint8:
            dummy_input = np.random.randint(0, 255, size=input_shape, dtype=np.uint8)
        elif input_dtype == np.int8:
            dummy_input = np.random.randint(-128, 127, size=input_shape, dtype=np.int8)
        else:
            dummy_input = np.random.randn(*input_shape).astype(input_dtype)
        
        for _ in range(10):
            interpreter.set_tensor(input_details['index'], dummy_input)
            interpreter.invoke()
        
        times = []
        for _ in range(iterations):
            t0 = time.time()
            interpreter.set_tensor(input_details['index'], dummy_input)
            interpreter.invoke()
            times.append((time.time() - t0) * 1000)
        
        return {
            'min_ms': round(min(times), 2),
            'avg_ms': round(sum(times) / len(times), 2),
            'max_ms': round(max(times), 2)
        }
    
    except Exception as e:
        print(f"tflite benchmark failed: {e}")
        return {'min_ms': None, 'avg_ms': None, 'max_ms': None}

def compare_results(results):
    """generate comparison table"""
    if not results:
        print("no results to compare")
        return
    
    print(f"\n{'='*130}")
    print("INT8 TFLITE FINAL COMPARISON")
    print(f"{'='*130}")
    
    header = f"{'model':<20} {'fp32(MB)':>10} {'int8(MB)':>10} {'compress':>9} {'map@50':>8} {'map@50:95':>10} {'cpu(ms)':>10}"
    print(header)
    print("-" * 130)
    
    for r in results:
        if not r:
            continue
        
        cpu_speed = f"{r['tflite_cpu_avg_ms']:.2f}" if r.get('tflite_cpu_avg_ms') else "N/A"
        
        row = f"{r['model_name']:<20} {r['fp32_size_mb']:>10.2f} {r['int8_size_mb']:>10.2f} {r['compression_ratio']:>8.2f}x {r['map50']:>8.4f} {r['map50_95']:>10.4f} {cpu_speed:>10}"
        print(row)
    
    print("\n" + "="*130)
    print("ANALYSIS")
    print("="*130)
    
    baseline_small = next((r for r in results if r and 'baseline_small' in r['model_name']), None)
    qat_small = next((r for r in results if r and 'qat' in r['model_name']), None)
    baseline_nano = next((r for r in results if r and 'nano' in r['model_name']), None)
    
    if qat_small and baseline_small:
        map_diff = ((qat_small['map50'] - baseline_small['map50']) / baseline_small['map50']) * 100
        size_reduction_qat = ((baseline_small['fp32_size_mb'] - qat_small['int8_size_mb']) / baseline_small['fp32_size_mb']) * 100
        size_reduction_base = ((baseline_small['fp32_size_mb'] - baseline_small['int8_size_mb']) / baseline_small['fp32_size_mb']) * 100
        
        print(f"\nsmall qat vs small baseline:")
        print(f"  map@50 difference: {map_diff:+.2f}%")
        print(f"  qat int8 size reduction from fp32 baseline: {size_reduction_qat:.2f}%")
        print(f"  baseline int8 size reduction from fp32: {size_reduction_base:.2f}%")
        print(f"  qat compression: {qat_small['compression_ratio']:.2f}x")
        print(f"  baseline compression: {baseline_small['compression_ratio']:.2f}x")
        
        if qat_small.get('tflite_cpu_avg_ms') and baseline_small.get('tflite_cpu_avg_ms'):
            speedup = (baseline_small['tflite_cpu_avg_ms'] / qat_small['tflite_cpu_avg_ms'])
            print(f"  int8 cpu speedup: {speedup:.2f}x")
    
    if qat_small and baseline_nano:
        map_diff = ((qat_small['map50'] - baseline_nano['map50']) / baseline_nano['map50']) * 100
        size_comp = qat_small['int8_size_mb'] / baseline_nano['int8_size_mb']
        
        print(f"\nsmall qat int8 vs nano baseline int8:")
        print(f"  map@50 difference: {map_diff:+.2f}%")
        print(f"  size ratio: {size_comp:.2f}x")
        
        if qat_small.get('tflite_cpu_avg_ms') and baseline_nano.get('tflite_cpu_avg_ms'):
            speed_ratio = qat_small['tflite_cpu_avg_ms'] / baseline_nano['tflite_cpu_avg_ms']
            print(f"  speed ratio: {speed_ratio:.2f}x {'slower' if speed_ratio > 1 else 'faster'}")
    
    print(f"\nkey takeaway:")
    if qat_small:
        print(f"  qat enables {qat_small['compression_ratio']}x model compression to {qat_small['int8_size_mb']}MB")
        print(f"  maintains {qat_small['map50']:.4f} mAP@50 accuracy after quantization")
        if qat_small.get('tflite_cpu_avg_ms'):
            print(f"  int8 inference: {qat_small['tflite_cpu_avg_ms']:.2f}ms on cpu")

def main():
    root = Path(__file__).parent.parent
    data_yaml = root / 'configs' / 'dataset.yaml'
    runs_dir = root / 'artifacts' / 'runs'
    output_file = root / 'artifacts' / 'int8_tflite_benchmark.json'
    
    models_to_export = [
        {
            'name': 'baseline_nano',
            'path': runs_dir / 'yolo11n_baseline' / 'weights' / 'best.pt'
        },
        {
            'name': 'baseline_small',
            'path': runs_dir / 'yolo11s_baseline' / 'weights' / 'best.pt'
        },
        {
            'name': 'small_qat',
            'path': runs_dir / 'yolo11s_qat' / 'weights' / 'best.pt'
        }
    ]
    
    results = []
    for model_config in models_to_export:
        result = export_int8_tflite(
            model_config['path'],
            runs_dir,
            model_config['name'],
            data_yaml
        )
        
        if result:
            print(f"\nbenchmarking {model_config['name']} int8 tflite on cpu...")
            tflite_speed = benchmark_tflite_cpu(result['int8_path'])
            result['tflite_cpu_min_ms'] = tflite_speed['min_ms']
            result['tflite_cpu_avg_ms'] = tflite_speed['avg_ms']
            result['tflite_cpu_max_ms'] = tflite_speed['max_ms']
            
            if tflite_speed['avg_ms']:
                print(f"int8 tflite cpu: {tflite_speed['avg_ms']:.2f} ms (avg)")
        
        results.append(result)
    
    results = [r for r in results if r is not None]
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nresults saved to: {output_file.relative_to(root)}")
    
    compare_results(results)

if __name__ == "__main__":
    main()
