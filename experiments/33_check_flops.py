"""
check flops (floating point operations) for all models
baseline vs qat comparison
"""

import torch
from pathlib import Path
from ultralytics import YOLO
import json

def get_model_flops(model_path, img_size=640):
    """get gflops for a model"""
    try:
        model = YOLO(str(model_path))
        
        # ultralytics yolo has built-in info() that shows flops
        info = model.info(verbose=False, detailed=False)
        
        # model info returns dict with GFLOPs
        if isinstance(info, dict):
            gflops = info.get('GFLOPs', None)
            params = info.get('parameters', None)
        else:
            # fallback: use model.model to get info
            try:
                from ultralytics.utils.torch_utils import get_flops
                gflops = get_flops(model.model, imgsz=img_size)
                params = sum(p.numel() for p in model.model.parameters())
            except:
                gflops = None
                params = sum(p.numel() for p in model.model.parameters())
        
        return {
            'gflops': round(gflops, 2) if gflops else None,
            'params': params,
            'params_M': round(params / 1e6, 2) if params else None
        }
    except Exception as e:
        print(f"  error: {e}")
        return None

def main():
    root = Path(__file__).parent.parent
    
    print("="*70)
    print("MODEL FLOPS ANALYSIS")
    print("="*70)
    
    models = {
        'nano_official': root / 'artifacts' / 'weights' / 'yolo11n.pt',
        'small_baseline': root / 'artifacts' / 'runs' / 'yolo11s_baseline' / 'weights' / 'best.pt',
        'small_qat': root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best.pt'
    }
    
    results = {}
    
    for name, path in models.items():
        print(f"\n{name}:")
        if not path.exists():
            print("  not found")
            continue
        
        size_mb = path.stat().st_size / (1024*1024)
        print(f"  size: {size_mb:.2f} MB")
        
        flops_info = get_model_flops(path)
        
        if flops_info:
            if flops_info['gflops']:
                print(f"  gflops: {flops_info['gflops']}")
            if flops_info['params_M']:
                print(f"  params: {flops_info['params_M']}M")
            
            results[name] = {
                'size_mb': round(size_mb, 2),
                'gflops': flops_info['gflops'],
                'params_M': flops_info['params_M']
            }
        else:
            results[name] = {
                'size_mb': round(size_mb, 2),
                'gflops': None,
                'params_M': None
            }
    
    print("\n" + "="*70)
    print("COMPARISON")
    print("="*70)
    
    if 'small_baseline' in results and 'small_qat' in results:
        baseline = results['small_baseline']
        qat = results['small_qat']
        
        print(f"\nsmall baseline:")
        print(f"  size: {baseline['size_mb']} MB")
        print(f"  gflops: {baseline['gflops']}")
        print(f"  params: {baseline['params_M']}M")
        
        print(f"\nsmall qat:")
        print(f"  size: {qat['size_mb']} MB")
        print(f"  gflops: {qat['gflops']}")
        print(f"  params: {qat['params_M']}M")
        
        if baseline['gflops'] and qat['gflops']:
            if baseline['gflops'] == qat['gflops']:
                print(f"\nflops unchanged: {baseline['gflops']} GFLOPs")
                print("(qat doesn't change architecture, only weight quantization)")
            else:
                diff = qat['gflops'] - baseline['gflops']
                pct = (diff / baseline['gflops']) * 100
                print(f"\nflops change: {diff:+.2f} GFLOPs ({pct:+.1f}%)")
    
    # save results
    output_file = root / 'artifacts' / 'flops_comparison.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nresults saved: {output_file}")
    print("="*70)

if __name__ == "__main__":
    main()
