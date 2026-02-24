"""
final qat benchmark - compare nano baseline vs small baseline vs small qat
metrics: map50, map50-95, speed (cpu onnx + t4), params, flops
"""

import json, torch, time, onnxruntime as ort
from pathlib import Path
from ultralytics import YOLO
from thop import profile
import numpy as np

def get_model_info(model_path):
    """get flops and params for a model"""
    try:
        model = YOLO(model_path)
        pt_model = model.model
        pt_model.eval()
        
        dummy = torch.randn(1, 3, 640, 640)
        flops, params = profile(pt_model, inputs=(dummy,), verbose=False)
        
        return {
            'flops_g': round(flops / 1e9, 2),
            'params_m': round(params / 1e6, 2),
            'model': model
        }
    except Exception as e:
        print(f"failed to get model info for {model_path.name}: {e}")
        return None

def benchmark_onnx_cpu(onnx_path, iterations=100):
    """benchmark onnx model on cpu"""
    try:
        session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
        input_name = session.get_inputs()[0].name
        input_shape = session.get_inputs()[0].shape
        
        if isinstance(input_shape[2], str) or isinstance(input_shape[3], str):
            input_shape = [1, 3, 640, 640]
        
        dummy_input = np.random.randn(*input_shape).astype(np.float32)
        
        for _ in range(10):
            _ = session.run(None, {input_name: dummy_input})
        
        times = []
        for _ in range(iterations):
            t0 = time.time()
            _ = session.run(None, {input_name: dummy_input})
            times.append((time.time() - t0) * 1000)
        
        return {
            'min_ms': round(min(times), 2),
            'avg_ms': round(sum(times) / len(times), 2),
            'max_ms': round(max(times), 2)
        }
    except Exception as e:
        print(f"failed to benchmark onnx cpu: {e}")
        return {'min_ms': None, 'avg_ms': None, 'max_ms': None}

def benchmark_t4_gpu(model, iterations=100):
    """benchmark model on t4 gpu"""
    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if device == 'cpu':
            print("warning: cuda not available, using cpu instead")
        
        model.to(device)
        dummy = torch.randn(1, 3, 640, 640).to(device)
        
        for _ in range(10):
            with torch.no_grad():
                _ = model(dummy)
        
        if device == 'cuda':
            torch.cuda.synchronize()
        
        times = []
        for _ in range(iterations):
            if device == 'cuda':
                torch.cuda.synchronize()
            
            t0 = time.time()
            with torch.no_grad():
                _ = model(dummy)
            
            if device == 'cuda':
                torch.cuda.synchronize()
            
            times.append((time.time() - t0) * 1000)
        
        return {
            'min_ms': round(min(times), 2),
            'avg_ms': round(sum(times) / len(times), 2),
            'max_ms': round(max(times), 2),
            'device': device
        }
    except Exception as e:
        print(f"failed to benchmark gpu: {e}")
        return {'min_ms': None, 'avg_ms': None, 'max_ms': None, 'device': 'failed'}

def validate_and_benchmark(model_name, weights_path, data_yaml, export_onnx=True):
    """comprehensive validation and benchmarking"""
    print(f"\n{'='*60}")
    print(f"benchmarking: {model_name}")
    print(f"{'='*60}")
    
    if not weights_path.exists():
        print(f"error: {weights_path} not found")
        return None
    
    model_info = get_model_info(weights_path)
    if not model_info:
        return None
    
    model = model_info['model']
    
    print(f"model info: {model_info['params_m']}M params, {model_info['flops_g']} GFLOPs")
    
    print("validating model...")
    val_results = model.val(data=data_yaml, verbose=False)
    
    map50 = round(val_results.box.map50, 4)
    map50_95 = round(val_results.box.map, 4)
    precision = round(val_results.box.mp, 4)
    recall = round(val_results.box.mr, 4)
    
    print(f"validation: mAP@50={map50}, mAP@50:95={map50_95}")
    
    onnx_path = None
    onnx_cpu_speed = {'min_ms': None, 'avg_ms': None, 'max_ms': None}
    
    if export_onnx:
        print("exporting to onnx...")
        try:
            onnx_path = model.export(format='onnx', dynamic=False, simplify=True)
            print(f"onnx exported: {onnx_path}")
            
            print("benchmarking onnx cpu...")
            onnx_cpu_speed = benchmark_onnx_cpu(Path(onnx_path))
            print(f"onnx cpu speed: {onnx_cpu_speed['avg_ms']} ms (avg)")
        except Exception as e:
            print(f"onnx export/benchmark failed: {e}")
    
    print("benchmarking t4/gpu...")
    gpu_speed = benchmark_t4_gpu(model.model)
    print(f"gpu speed: {gpu_speed['avg_ms']} ms (avg) on {gpu_speed['device']}")
    
    model_size_mb = round(weights_path.stat().st_size / (1024 * 1024), 2)
    
    return {
        'model_name': model_name,
        'weights_path': str(weights_path),
        'params_m': model_info['params_m'],
        'flops_g': model_info['flops_g'],
        'model_size_mb': model_size_mb,
        'map50': map50,
        'map50_95': map50_95,
        'precision': precision,
        'recall': recall,
        'onnx_cpu_min_ms': onnx_cpu_speed['min_ms'],
        'onnx_cpu_avg_ms': onnx_cpu_speed['avg_ms'],
        'onnx_cpu_max_ms': onnx_cpu_speed['max_ms'],
        'gpu_min_ms': gpu_speed['min_ms'],
        'gpu_avg_ms': gpu_speed['avg_ms'],
        'gpu_max_ms': gpu_speed['max_ms'],
        'gpu_device': gpu_speed['device'],
        'onnx_path': str(onnx_path) if onnx_path else None
    }

def compare_results(results):
    """generate comparison table"""
    if not results:
        print("no results to compare")
        return
    
    print(f"\n{'='*120}")
    print("FINAL COMPARISON TABLE")
    print(f"{'='*120}")
    
    header = f"{'model':<20} {'params(M)':>10} {'flops(G)':>10} {'size(MB)':>10} {'map@50':>8} {'map@50:95':>10} {'cpu(ms)':>10} {'gpu(ms)':>10}"
    print(header)
    print("-" * 120)
    
    for r in results:
        cpu_speed = f"{r['onnx_cpu_avg_ms']:.2f}" if r['onnx_cpu_avg_ms'] else "N/A"
        gpu_speed = f"{r['gpu_avg_ms']:.2f}" if r['gpu_avg_ms'] else "N/A"
        
        row = f"{r['model_name']:<20} {r['params_m']:>10.2f} {r['flops_g']:>10.2f} {r['model_size_mb']:>10.2f} {r['map50']:>8.4f} {r['map50_95']:>10.4f} {cpu_speed:>10} {gpu_speed:>10}"
        print(row)
    
    print("\n" + "="*120)
    print("ANALYSIS")
    print("="*120)
    
    baseline_small = next((r for r in results if 'baseline' in r['model_name'] and 'small' in r['model_name']), None)
    qat_small = next((r for r in results if 'qat' in r['model_name']), None)
    baseline_nano = next((r for r in results if 'nano' in r['model_name']), None)
    
    if qat_small and baseline_small:
        map_diff = ((qat_small['map50'] - baseline_small['map50']) / baseline_small['map50']) * 100
        size_reduction = ((baseline_small['model_size_mb'] - qat_small['model_size_mb']) / baseline_small['model_size_mb']) * 100
        
        print(f"\nsmall qat vs small baseline:")
        print(f"  map@50 change: {map_diff:+.2f}%")
        print(f"  size reduction: {size_reduction:.2f}%")
        
        if qat_small['onnx_cpu_avg_ms'] and baseline_small['onnx_cpu_avg_ms']:
            cpu_speedup = (baseline_small['onnx_cpu_avg_ms'] / qat_small['onnx_cpu_avg_ms'])
            print(f"  cpu speedup: {cpu_speedup:.2f}x")
        
        if qat_small['gpu_avg_ms'] and baseline_small['gpu_avg_ms']:
            gpu_speedup = (baseline_small['gpu_avg_ms'] / qat_small['gpu_avg_ms'])
            print(f"  gpu speedup: {gpu_speedup:.2f}x")
    
    if qat_small and baseline_nano:
        map_diff = ((qat_small['map50'] - baseline_nano['map50']) / baseline_nano['map50']) * 100
        size_diff = ((qat_small['model_size_mb'] - baseline_nano['model_size_mb']) / baseline_nano['model_size_mb']) * 100
        
        print(f"\nsmall qat vs nano baseline:")
        print(f"  map@50 difference: {map_diff:+.2f}%")
        print(f"  size difference: {size_diff:+.2f}%")
        
        if qat_small['onnx_cpu_avg_ms'] and baseline_nano['onnx_cpu_avg_ms']:
            cpu_ratio = qat_small['onnx_cpu_avg_ms'] / baseline_nano['onnx_cpu_avg_ms']
            print(f"  cpu speed ratio: {cpu_ratio:.2f}x {'slower' if cpu_ratio > 1 else 'faster'}")
        
        if qat_small['gpu_avg_ms'] and baseline_nano['gpu_avg_ms']:
            gpu_ratio = qat_small['gpu_avg_ms'] / baseline_nano['gpu_avg_ms']
            print(f"  gpu speed ratio: {gpu_ratio:.2f}x {'slower' if gpu_ratio > 1 else 'faster'}")

def main():
    root = Path(__file__).parent.parent
    data_yaml = root / 'configs' / 'dataset.yaml'
    weights_dir = root / 'artifacts' / 'weights'
    runs_dir = root / 'artifacts' / 'runs'
    output_file = root / 'artifacts' / 'qat_final_benchmark.json'
    
    models_to_test = [
        {
            'name': 'baseline_nano',
            'path': runs_dir / 'yolo11n_baseline' / 'weights' / 'best.pt',
            'export_onnx': True
        },
        {
            'name': 'baseline_small',
            'path': runs_dir / 'yolo11s_baseline' / 'weights' / 'best.pt',
            'export_onnx': True
        },
        {
            'name': 'small_qat',
            'path': runs_dir / 'yolo11s_qat' / 'weights' / 'best.pt',
            'export_onnx': True
        }
    ]
    
    results = []
    for model_config in models_to_test:
        result = validate_and_benchmark(
            model_config['name'],
            model_config['path'],
            data_yaml,
            export_onnx=model_config.get('export_onnx', True)
        )
        if result:
            results.append(result)
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nresults saved to: {output_file.relative_to(root)}")
    
    compare_results(results)

if __name__ == "__main__":
    main()
