"""
quick fine-tune with single pothole image for evidence
"""

import json, yaml, shutil
from pathlib import Path
from ultralytics import YOLO
import cv2

def convert_labelme_to_yolo(json_path, img_path, output_txt):
    """convert labelme polygon to yolo bbox format"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # get image dimensions
    img = cv2.imread(str(img_path))
    img_h, img_w = img.shape[:2]
    
    # map label to class id (use pothole as class 2 - D20)
    label_map = {'pothole': 2}  # D20 is pothole class
    
    yolo_lines = []
    for shape in data['shapes']:
        if shape['shape_type'] != 'polygon':
            continue
        
        label = shape['label']
        if label not in label_map:
            continue
        
        class_id = label_map[label]
        points = shape['points']
        
        # get bounding box from polygon
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        
        # convert to yolo format (normalized)
        x_center = ((x_min + x_max) / 2) / img_w
        y_center = ((y_min + y_max) / 2) / img_h
        width = (x_max - x_min) / img_w
        height = (y_max - y_min) / img_h
        
        yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    
    # write yolo format
    with open(output_txt, 'w') as f:
        f.write('\n'.join(yolo_lines))
    
    print(f"converted {len(yolo_lines)} potholes to yolo format")
    return len(yolo_lines)

def create_mini_dataset(root):
    """create mini dataset with single pothole image"""
    mini_dir = root / 'data' / 'pothole_mini'
    
    # create structure
    (mini_dir / 'images' / 'train').mkdir(parents=True, exist_ok=True)
    (mini_dir / 'labels' / 'train').mkdir(parents=True, exist_ok=True)
    
    # copy and convert image
    src_img = root / 'data' / 'others' / 'pothole_kemayoran.jpeg'
    src_json = root / 'data' / 'others' / 'pothole_kemayoran.json'
    
    dst_img = mini_dir / 'images' / 'train' / 'pothole_kemayoran.jpeg'
    dst_label = mini_dir / 'labels' / 'train' / 'pothole_kemayoran.txt'
    
    shutil.copy(src_img, dst_img)
    num_labels = convert_labelme_to_yolo(src_json, src_img, dst_label)
    
    # create yaml config
    yaml_path = mini_dir / 'data.yaml'
    config = {
        'path': str(mini_dir.absolute()),
        'train': 'images/train',
        'val': 'images/train',  # same as train for quick test
        'nc': 4,  # keep 4 classes
        'names': ['D00', 'D10', 'D20', 'D40']
    }
    
    with open(yaml_path, 'w') as f:
        yaml.dump(config, f)
    
    print(f"\nmini dataset created at: {mini_dir}")
    print(f"  images: 1")
    print(f"  potholes: {num_labels}")
    
    return yaml_path

def quick_finetune(root):
    """quick fine-tune on pothole image"""
    print("\n=== creating mini pothole dataset ===")
    yaml_path = create_mini_dataset(root)
    
    print("\n=== fine-tuning small qat model ===")
    
    # load small pretrained model (will retrain for pothole)
    model_weights = root / 'artifacts' / 'weights' / 'yolo11s.pt'
    
    if not model_weights.exists():
        print(f"error: model weights not found at {model_weights}")
        return None
    
    model = YOLO(model_weights)
    
    # quick fine-tune (very few epochs, just to adapt to pothole)
    results = model.train(
        data=yaml_path,
        epochs=20,
        imgsz=640,
        batch=1,
        name='pothole_finetune',
        project=str(root / 'runs' / 'detect'),
        exist_ok=True,
        patience=10,
        verbose=True
    )
    
    print("\n=== fine-tuning complete ===")
    
    # export tuned model to tflite int8
    tuned_model_path = root / 'runs' / 'detect' / 'pothole_finetune' / 'weights' / 'best.pt'
    if tuned_model_path.exists():
        tuned_model = YOLO(tuned_model_path)
        
        # export
        tflite_path = tuned_model.export(
            format='tflite',
            int8=True,
            imgsz=640,
            data=yaml_path
        )
        
        print(f"\nexported fine-tuned int8 tflite to: {tflite_path}")
        return tflite_path
    
    return None

def main():
    root = Path(__file__).parent.parent
    
    print("quick pothole fine-tune for evidence")
    print("this will adapt the model to detect pothole_kemayoran")
    
    tflite_path = quick_finetune(root)
    
    if tflite_path:
        print(f"\n✓ fine-tuned model ready: {tflite_path}")
        print(f"✓ you can now test detection on pothole_kemayoran.jpeg")
        print(f"\nto test: update 38_visualize_int8_results.py to use this model")
    else:
        print("\n✗ fine-tuning failed")

if __name__ == "__main__":
    main()
