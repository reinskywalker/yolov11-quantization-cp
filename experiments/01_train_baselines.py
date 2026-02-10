"""
train nano and small baselines
"""

import os, yaml, torch, json, time
from ultralytics import YOLO
from pathlib import Path

def train_model(name, weights, cfg, data, out_dir):
    final = Path(out_dir) / f'{name}_baseline' / 'weights' / 'best.pt'
    metrics_file = Path(out_dir) / f'{name}_baseline' / 'metrics.json'
    
    if final.exists() and metrics_file.exists():
        print(f"\n{name} baseline already trained, loading existing metrics...")
        with open(metrics_file, 'r') as f:
            return json.load(f)
    
    with open(cfg, 'r') as f:
        hp = yaml.safe_load(f)

    epochs = int(hp.get('epochs', 50))
    batch = int(hp.get('batch_size', 16))
    img_sz = int(hp.get('img_size', 640))
    workers = int(hp.get('workers', 4))
    opt = str(hp.get('optimizer', 'AdamW'))
    lr = float(hp.get('lr0', 0.01)) if isinstance(hp.get('lr0'), (int, float)) else 0.01
    patience = int(hp.get('patience', 10))
    seed = int(hp.get('seed', 42))
    device = hp.get('device', '0')
    
    print(f"\ntraining {name}...")
    model = YOLO(weights)
    
    start = time.time()
    model.train(
        data=data, epochs=epochs, batch=batch, imgsz=img_sz,
        device=device, workers=workers, optimizer=opt, lr0=lr,
        patience=patience, seed=seed, project=out_dir,
        name=f'{name}_baseline', exist_ok=True, verbose=True
    )
    train_time = time.time() - start
    
    val_res = model.val(data=data)
    
    onnx = model.export(format='onnx', dynamic=False, simplify=True)
    
    model.to('cuda' if torch.cuda.is_available() else 'cpu')
    dummy = torch.randn(1, 3, img_sz, img_sz).to(model.device)
    
    for _ in range(10): _ = model(dummy)
    
    times = []
    for _ in range(100):
        t0 = time.time()
        _ = model(dummy)
        times.append((time.time() - t0) * 1000)
    
    final = Path(out_dir) / f'{name}_baseline' / 'weights' / 'best.pt'
    size = os.path.getsize(final) / (1024 * 1024)
    
    metrics = {
        'model_name': name,
        'scenario': 'baseline',
        'final_size_mb': round(size, 2),
        'training_time_minutes': round(train_time / 60, 2),
        'mAP50': round(val_res.box.map50, 4),
        'mAP50_95': round(val_res.box.map, 4),
        'precision': round(val_res.box.mp, 4),
        'recall': round(val_res.box.mr, 4),
        'avg_inference_time_ms': round(sum(times) / len(times), 2),
        'weights_path': str(final),
        'onnx_path': str(onnx)
    }
    
    with open(Path(out_dir) / f'{name}_baseline' / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
    
    print(f"{name} done: mAP@50={metrics['mAP50']:.4f}, size={metrics['final_size_mb']}MB\n")
    return metrics

def main():
    root = Path(__file__).parent.parent
    cfg = root / 'configs' / 'model_hyperparams.yaml'
    data = root / 'configs' / 'dataset.yaml'
    out = root / 'artifacts' / 'runs'
    out.mkdir(parents=True, exist_ok=True)
    
    models = [
        ('yolo11n', root / 'artifacts' / 'weights' / 'yolo11n.pt'),
        ('yolo11s', root / 'artifacts' / 'weights' / 'yolo11s.pt')
    ]
    
    results = [train_model(n, w, cfg, data, out) for n, w in models]
    
    with open(out / 'baseline_summary.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    print("baselines complete!")

if __name__ == "__main__":
    main()
