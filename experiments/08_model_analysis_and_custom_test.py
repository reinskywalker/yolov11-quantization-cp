"""
analyze model architecture (params, layers) and test on custom image
"""

import os
import json
import time
from pathlib import Path
from ultralytics import YOLO
import torch
from PIL import Image, ImageDraw, ImageFont

def count_parameters(model):
    """count total and trainable parameters"""
    total = sum(p.numel() for p in model.model.parameters())
    trainable = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
    return total, trainable

def get_model_info(model_path, model_name):
    """extract model architecture information"""
    if not os.path.exists(model_path):
        print(f"[warn] {model_name}: model not found at {model_path}")
        return None
    
    model = YOLO(model_path)
    
    total_params, trainable_params = count_parameters(model)
    
    num_layers = len(list(model.model.named_modules()))
    
    conv_layers = sum(1 for m in model.model.modules() if isinstance(m, torch.nn.Conv2d))
    
    file_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    
    info = {
        'model_name': model_name,
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'total_layers': num_layers,
        'conv_layers': conv_layers,
        'file_size_mb': round(file_size_mb, 2),
        'model_path': str(model_path)
    }
    
    print(f"\n{model_name}:")
    print(f"  parameters: {total_params:,} (trainable: {trainable_params:,})")
    print(f"  layers: {num_layers} (conv: {conv_layers})")
    print(f"  file size: {file_size_mb:.2f} MB")
    
    return info

def test_on_custom_image(model_path, image_path, model_name, output_dir):
    """run inference on custom image and save annotated result"""
    if not os.path.exists(model_path):
        print(f"[warn] {model_name}: model not found")
        return None
    
    if not os.path.exists(image_path):
        print(f"[warn] image not found: {image_path}")
        return None
    
    model = YOLO(model_path)
    model.to('cuda' if torch.cuda.is_available() else 'cpu')
    
    inference_times = []
    results_list = []
    
    for conf_threshold in [0.01, 0.05, 0.1, 0.25]:
        start = time.time()
        results = model(image_path, verbose=False, conf=conf_threshold)
        inference_time = (time.time() - start) * 1000
        
        detection_count = len(results[0].boxes) if results[0].boxes else 0
        results_list.append((conf_threshold, detection_count, results))
        
        if detection_count > 0:
            inference_times.append(inference_time)
            break
    
    if not inference_times:
        for _ in range(10):
            start = time.time()
            results = model(image_path, verbose=False, conf=0.01)
            inference_times.append((time.time() - start) * 1000)
        results = results_list[0][2]
    
    avg_time = sum(inference_times) / len(inference_times)
    
    result = results[0]
    detections = []
    
    if result.boxes:
        for box in result.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].cpu().numpy()
            
            detections.append({
                'class': model.names[cls],
                'confidence': round(conf, 3),
                'bbox': [float(x) for x in xyxy]
            })
    
    img = Image.open(image_path).convert('RGB')
    draw = ImageDraw.Draw(img)
    
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()
    
    for det in detections:
        bbox = det['bbox']
        label = f"{det['class']} {det['confidence']:.2f}"
        
        draw.rectangle(bbox, outline='red', width=3)
        
        text_bbox = draw.textbbox((bbox[0], bbox[1] - 25), label, font=font)
        draw.rectangle(text_bbox, fill='red')
        draw.text((bbox[0], bbox[1] - 25), label, fill='white', font=font)
    
    output_path = Path(output_dir) / f"{model_name}_detection.jpg"
    img.save(output_path)
    
    test_result = {
        'model_name': model_name,
        'image_path': str(image_path),
        'detections': detections,
        'num_detections': len(detections),
        'avg_inference_time_ms': round(avg_time, 2),
        'annotated_image': str(output_path)
    }
    
    print(f"\n{model_name} on custom image:")
    print(f"  detections: {len(detections)}")
    print(f"  inference time: {avg_time:.2f} ms")
    for i, det in enumerate(detections, 1):
        print(f"    {i}. {det['class']}: {det['confidence']:.3f} at {det['bbox']}")
    print(f"  saved: {output_path}")
    
    return test_result

def main():
    root = Path(__file__).parent.parent
    runs_dir = root / 'artifacts' / 'runs'
    output_dir = root / 'artifacts' / 'custom_test_results'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    custom_image = root / 'data' / 'others' / 'pothole_kemayoran.jpeg'
    
    models = {
        'nano_baseline': runs_dir / 'yolo11n_baseline' / 'weights' / 'best.pt',
        'small_baseline': runs_dir / 'yolo11s_baseline' / 'weights' / 'best.pt',
        'small_qat': runs_dir / 'yolo11s_qat' / 'weights' / 'best.pt',
        'small_pruned': runs_dir / 'yolo11s_pruned' / 'weights' / 'best.pt',
        'small_structural_v2': runs_dir / 'yolo11s_structural_pruned_v2' / 'weights' / 'best.pt',
    }
    
    print("="*60)
    print("Model Architecture Analysis")
    print("="*60)
    
    model_info = {}
    for name, path in models.items():
        info = get_model_info(path, name)
        if info:
            model_info[name] = info
    
    info_path = output_dir / 'model_architecture_comparison.json'
    with open(info_path, 'w') as f:
        json.dump(model_info, f, indent=4)
    print(f"\narchitecture info saved: {info_path}")
    
    print("\n" + "="*60)
    print("Custom Image Inference Test")
    print("="*60)
    
    test_results = {}
    for name, path in models.items():
        result = test_on_custom_image(path, custom_image, name, output_dir)
        if result:
            test_results[name] = result
    
    results_path = output_dir / 'custom_image_test_results.json'
    with open(results_path, 'w') as f:
        json.dump(test_results, f, indent=4)
    
    print("\n" + "="*60)
    print("Analysis Complete!")
    print("="*60)
    print(f"results saved to: {output_dir}")
    print("="*60)

if __name__ == "__main__":
    main()
