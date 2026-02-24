from pathlib import Path
from ultralytics import YOLO

root = Path(__file__).resolve().parents[1]
image_path = root / "data" / "others" / "pothole_kemayoran.jpeg"
model_path = root / "artifacts" / "runs" / "yolo11s_qat" / "weights" / "best.pt"
output_dir = root / "artifacts" / "predictions" / "kemayoran_qat"

if not image_path.exists():
    raise FileNotFoundError(f"Image not found: {image_path}")
if not model_path.exists():
    raise FileNotFoundError(f"QAT model not found: {model_path}")

model = YOLO(str(model_path))

results = model.predict(
    source=str(image_path),
    conf=0.001,
    save=True,
    project=str(output_dir),
    name="run",
    exist_ok=True,
    verbose=False,
)

result = results[0]
boxes = result.boxes

class_counts = {}
if boxes is not None and len(boxes) > 0:
    cls_ids = boxes.cls.tolist()
    for class_id in cls_ids:
        class_id = int(class_id)
        class_name = model.names.get(class_id, str(class_id))
        class_counts[class_name] = class_counts.get(class_name, 0) + 1

print("=" * 70)
print("QAT DETECTION RESULT - pothole_kemayoran.jpeg")
print("=" * 70)
print(f"Model: {model_path}")
print(f"Image: {image_path}")
print(f"Total detections: {0 if boxes is None else len(boxes)}")
print("Class counts:")
if class_counts:
    for class_name, count in sorted(class_counts.items(), key=lambda kv: kv[1], reverse=True):
        print(f"  - {class_name}: {count}")
else:
    print("  - No detections")

saved_image = output_dir / "run" / image_path.name
print(f"Saved prediction image: {saved_image}")
print("=" * 70)
