"""
convert labelme JSON labels to YOLO .txt format
"""

import json
import os
from pathlib import Path
from PIL import Image

def json_to_yolo(json_path, image_path, output_txt_path):
    """convert single labelme json to yolo format"""
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
    except:
        print(f"[error] failed to read: {json_path}")
        return False
    
    img = Image.open(image_path)
    img_width, img_height = img.size
    
    class_map = {'pothole': 0, 'crack': 1}
    
    with open(output_txt_path, 'w') as f:
        for shape in data.get('shapes', []):
            label = shape.get('label', '').lower()
            
            if label not in class_map:
                print(f"  [warn] unknown class: {label} in {json_path}")
                continue
            
            points = shape.get('points', [])
            if len(points) < 2:
                continue
            
            x_coords = [p[0] for p in points]
            y_coords = [p[1] for p in points]
            
            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)
            
            x_center = (x_min + x_max) / 2 / img_width
            y_center = (y_min + y_max) / 2 / img_height
            width = (x_max - x_min) / img_width
            height = (y_max - y_min) / img_height
            
            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            width = max(0, min(1, width))
            height = max(0, min(1, height))
            
            class_id = class_map[label]
            f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
    
    return True

def convert_all():
    """convert all labeled images"""
    root = Path(__file__).parent.parent
    images_dir = root / 'data' / 'road_damage' / 'RDD_SPLIT' / 'test' / 'images'
    json_dir = root / 'data' / 'road_damage' / 'RDD_SPLIT' / 'test' / 'temp_labelme'
    labels_dir = root / 'data' / 'road_damage' / 'RDD_SPLIT' / 'test' / 'labels'
    
    labels_dir.mkdir(exist_ok=True)
    
    json_files = list(json_dir.glob('*.json'))
    
    if not json_files:
        print("[error] no .json files found")
        print(f"make sure you labeled images with: labelme {images_dir} --labels pothole,crack")
        return
    
    print(f"found {len(json_files)} json files")
    print("converting to YOLO format...\n")
    
    converted = 0
    for json_path in json_files:
        image_name = json_path.stem
        image_path = images_dir / f"{image_name}.jpg"
        
        if not image_path.exists():
            print(f"[skip] image not found: {image_path}")
            continue
        
        output_txt = labels_dir / f"{image_name}.txt"
        
        if json_to_yolo(json_path, image_path, output_txt):
            converted += 1
            print(f"[ok] {image_name}")
    
    print(f"\n{'='*60}")
    print(f"conversion complete: {converted}/{len(json_files)} files converted")
    print(f"labels saved to: {labels_dir}")
    print(f"{'='*60}")
    
    print(f"\nnext steps:")
    print(f"  1. manually review labels:")
    print(f"     labelme {images_dir} --labels pothole,crack")
    print(f"  2. fix any errors in JSON")
    print(f"  3. rerun this script to update .txt files")
    print(f"  4. split data:")
    print(f"     - move 80 images+labels to train/")
    print(f"     - move 20 images+labels to val/")
    print(f"  5. retrain models with updated dataset")

if __name__ == "__main__":
    convert_all()
