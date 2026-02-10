"""
compare original models vs indonesia-retrained models on custom pothole image
"""

import os
import time
from pathlib import Path
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import json

def test_model_on_custom(model_path, image_path, model_name):
    """test single model on custom image"""
    if not model_path.exists():
        return None
    
    model = YOLO(str(model_path))
    model_size = os.path.getsize(model_path) / (1024 * 1024)
    
    inference_times = []
    detections = []
    
    # Use very low confidence to see all potential detections
    conf_threshold = 0.01
    
    for _ in range(5):
        start = time.time()
        results = model(str(image_path), verbose=False, conf=conf_threshold)
        inference_times.append((time.time() - start) * 1000)
    
    if results[0].boxes and len(results[0].boxes) > 0:
        for box in results[0].boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].cpu().numpy()
            
            detections.append({
                'class': model.names[cls],
                'confidence': round(conf, 3),
                'bbox': [float(x) for x in xyxy]
            })
    
    avg_time = sum(inference_times) / len(inference_times) if inference_times else 0
    
    return {
        'model_name': model_name,
        'model_size_mb': round(model_size, 2),
        'detections': detections,
        'num_detections': len(detections),
        'avg_inference_ms': round(avg_time, 2)
    }

def save_annotated_image(image_path, detections, output_path, title):
    """save image with detection boxes"""
    img = Image.open(image_path).convert('RGB')
    draw = ImageDraw.Draw(img)
    
    try:
        font = ImageFont.truetype("arial.ttf", 24)
        title_font = ImageFont.truetype("arial.ttf", 36)
    except:
        font = ImageFont.load_default()
        title_font = ImageFont.load_default()
    
    draw.text((10, 10), title, fill='yellow', font=title_font)
    
    colors = {'pothole': 'red', 'crack': 'orange'}
    
    for det in detections:
        bbox = det['bbox']
        label = f"{det['class']} {det['confidence']:.2f}"
        color = colors.get(det['class'], 'white')
        
        draw.rectangle([bbox[0], bbox[1], bbox[2], bbox[3]], outline=color, width=3)
        draw.text((bbox[0], bbox[1] - 30), label, fill=color, font=font)
    
    img.save(output_path)

def main():
    root = Path(__file__).parent.parent
    custom_image = root / 'data' / 'others' / 'pothole_kemayoran.jpeg'
    output_dir = root / 'artifacts' / 'final_comparison'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*70)
    print("FINAL COMPARISON: ORIGINAL vs INDONESIA-RETRAINED MODELS")
    print("="*70)
    print(f"\ntest image: {custom_image.name}\n")
    
    models = {
        'Original Models': {
            'nano_baseline': root / 'artifacts' / 'runs' / 'yolo11n_baseline' / 'weights' / 'best.pt',
            'small_baseline': root / 'artifacts' / 'runs' / 'yolo11s_baseline' / 'weights' / 'best.pt',
            'small_qat': root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best.pt',
        },
        'Indonesia-Retrained': {
            'nano_indonesia': root / 'artifacts' / 'runs' / 'nano_indonesia_retrained2' / 'weights' / 'best.pt',
            'small_indonesia': root / 'artifacts' / 'runs' / 'small_indonesia_retrained2' / 'weights' / 'best.pt',
            'small_qat_indonesia': root / 'artifacts' / 'runs' / 'small_qat_indonesia_retrained2' / 'weights' / 'best.pt',
        }
    }
    
    all_results = {}
    
    for category, model_dict in models.items():
        print(f"\n{category}:")
        print("-"*70)
        
        for name, path in model_dict.items():
            result = test_model_on_custom(path, custom_image, name)
            
            if result:
                all_results[name] = result
                
                print(f"\n{name}:")
                print(f"  size: {result['model_size_mb']} MB")
                print(f"  inference: {result['avg_inference_ms']:.2f} ms")
                print(f"  detections: {result['num_detections']}")
                
                if result['detections']:
                    for det in result['detections']:
                        print(f"    - {det['class']}: {det['confidence']:.3f}")
                    
                    output_img = output_dir / f"{name}_detection.jpg"
                    save_annotated_image(custom_image, result['detections'], output_img, name)
                    print(f"  saved: {output_img}")
                else:
                    print(f"  [no detections found]")
            else:
                print(f"\n{name}: [model not found]")
    
    with open(output_dir / 'comparison_results.json', 'w') as f:
        json.dump(all_results, f, indent=4)
    
    print(f"\n{'='*70}")
    print("SUMMARY")
    print("="*70)
    
    print("\nDetection Counts:")
    for name, result in all_results.items():
        category = 'ORIGINAL' if 'indonesia' not in name else 'RETRAINED'
        print(f"  [{category:10}] {name:20} → {result['num_detections']} detections")
    
    print("\nInference Speed (ms):")
    for name, result in all_results.items():
        category = 'ORIGINAL' if 'indonesia' not in name else 'RETRAINED'
        print(f"  [{category:10}] {name:20} → {result['avg_inference_ms']:.2f} ms")
    
    print(f"\nResults saved to: {output_dir}")
    print(f"JSON: {output_dir / 'comparison_results.json'}")
    print(f"Images: {output_dir}/*.jpg")

if __name__ == "__main__":
    main()
