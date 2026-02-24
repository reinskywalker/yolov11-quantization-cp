"""
comprehensive metrics - auto scan all models for map and flops
"""

import json, torch
from pathlib import Path
from ultralytics import YOLO
from thop import profile

def get_flops(model_path):
    """calculate flops for a model"""
    try:
        model = YOLO(model_path)
        pt_model = model.model
        pt_model.eval()
        
        dummy = torch.randn(1, 3, 640, 640)
        flops, params = profile(pt_model, inputs=(dummy,), verbose=False)
        
        return {
            'flops_g': round(flops / 1e9, 2),
            'params_m': round(params / 1e6, 2)
        }
    except Exception as e:
        print(f"failed to calculate flops for {model_path.name}: {e}")
        return {'flops_g': None, 'params_m': None}

def scan_models(runs_dir):
    """scan all model directories and extract metrics"""
    results = []
    
    for model_dir in runs_dir.iterdir():
        if not model_dir.is_dir():
            continue
            
        metrics_file = model_dir / 'metrics.json'
        weights_file = model_dir / 'weights' / 'best.pt'
        
        if not metrics_file.exists():
            continue
            
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)
        
        entry = {
            'scenario': metrics.get('scenario', model_dir.name),
            'model': metrics.get('model_name', 'unknown'),
            'map50': metrics.get('mAP50', 0),
            'map50_95': metrics.get('mAP50_95', 0),
            'precision': metrics.get('precision', 0),
            'recall': metrics.get('recall', 0),
            'size_mb': metrics.get('int8_size_mb') or metrics.get('fp32_size_mb', 0),
            'compression': metrics.get('compression_ratio', 1.0),
            'inference_ms': metrics.get('avg_inference_time_ms', 0),
            'weights_path': str(weights_file.relative_to(runs_dir.parent.parent))
        }
        
        if weights_file.exists():
            flops_data = get_flops(weights_file)
            entry.update(flops_data)
        else:
            entry.update({'flops_g': None, 'params_m': None})
        
        results.append(entry)
    
    return sorted(results, key=lambda x: x['scenario'])

def compare_baselines(runs_dir, weights_dir):
    """compare original pretrained baseline models"""
    baselines = []
    
    for weight_file in weights_dir.glob('yolo11*.pt'):
        if 'qat' in weight_file.name or 'pruned' in weight_file.name:
            continue
            
        flops_data = get_flops(weight_file)
        size_mb = weight_file.stat().st_size / (1024 * 1024)
        
        baselines.append({
            'model': weight_file.stem,
            'size_mb': round(size_mb, 2),
            'flops_g': flops_data['flops_g'],
            'params_m': flops_data['params_m']
        })
    
    return sorted(baselines, key=lambda x: x['params_m'] or 0)

def generate_report(runs_dir, weights_dir, output_file):
    """generate comprehensive metrics report"""
    
    print("scanning trained models...")
    trained = scan_models(runs_dir)
    
    print("scanning baseline models...")
    baselines = compare_baselines(runs_dir, weights_dir)
    
    report = {
        'baselines': baselines,
        'trained_models': trained,
        'summary': {
            'total_models': len(trained),
            'best_map50': max((m['map50'] for m in trained), default=0),
            'best_compression': max((m['compression'] for m in trained), default=1.0),
            'smallest_size_mb': min((m['size_mb'] for m in trained if m['size_mb'] > 0), default=0)
        }
    }
    
    with open(output_file, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\nbaseline models:")
    print(f"{'model':<15} {'params (M)':>12} {'flops (G)':>12} {'size (MB)':>12}")
    print("-" * 55)
    for b in baselines:
        print(f"{b['model']:<15} {b['params_m']:>12.2f} {b['flops_g']:>12.2f} {b['size_mb']:>12.2f}")
    
    print(f"\ntrained models comparison:")
    print(f"{'scenario':<20} {'map@50':>8} {'map@50:95':>10} {'flops(G)':>10} {'size(MB)':>10} {'compress':>9} {'latency(ms)':>12}")
    print("-" * 95)
    for t in trained:
        flops = f"{t['flops_g']:.2f}" if t['flops_g'] else "N/A"
        print(f"{t['scenario']:<20} {t['map50']:>8.4f} {t['map50_95']:>10.4f} {flops:>10} {t['size_mb']:>10.2f} {t['compression']:>9.2f}x {t['inference_ms']:>11.2f}")
    
    print(f"\nsummary:")
    print(f"  total models trained: {report['summary']['total_models']}")
    print(f"  best map@50: {report['summary']['best_map50']:.4f}")
    print(f"  best compression: {report['summary']['best_compression']:.2f}x")
    print(f"  smallest model: {report['summary']['smallest_size_mb']:.2f} MB")
    
    print(f"\nfull report saved to: {output_file.relative_to(output_file.parent.parent)}")

def main():
    root = Path(__file__).parent.parent
    runs_dir = root / 'artifacts' / 'runs'
    weights_dir = root / 'artifacts' / 'weights'
    output_file = root / 'artifacts' / 'comprehensive_metrics.json'
    
    if not runs_dir.exists():
        print(f"error: {runs_dir} not found")
        return
    
    generate_report(runs_dir, weights_dir, output_file)

if __name__ == "__main__":
    main()
