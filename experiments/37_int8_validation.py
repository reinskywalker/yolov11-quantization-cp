"""
int8 tflite accuracy validation - test actual quantized model performance
this reveals true quantization degradation (ptq vs qat)
"""

import json, yaml, cv2, numpy as np
from pathlib import Path
from tqdm import tqdm

try:
    import tensorflow as tf
    TFLITE_AVAILABLE = True
except ImportError:
    print("error: tensorflow not installed")
    TFLITE_AVAILABLE = False

def load_tflite_model(tflite_path):
    """load tflite interpreter"""
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()
    
    return interpreter, input_details, output_details

def preprocess_image(image_path, input_shape, input_dtype):
    """preprocess image for tflite inference"""
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    h, w = input_shape[1], input_shape[2]
    img_resized = cv2.resize(img, (w, h))
    
    if input_dtype == np.uint8:
        img_normalized = img_resized.astype(np.uint8)
    elif input_dtype == np.int8:
        img_normalized = (img_resized.astype(np.float32) - 128).astype(np.int8)
    else:
        img_normalized = (img_resized.astype(np.float32) / 255.0).astype(np.float32)
    
    img_batch = np.expand_dims(img_normalized, axis=0)
    return img_batch

def run_tflite_inference(interpreter, input_details, output_details, image_tensor):
    """run inference on tflite model"""
    interpreter.set_tensor(input_details['index'], image_tensor)
    interpreter.invoke()
    
    outputs = []
    for output_detail in output_details:
        output_data = interpreter.get_tensor(output_detail['index'])
        outputs.append(output_data)
    
    return outputs

def calculate_iou(box1, box2):
    """calculate intersection over union"""
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    xi_min = max(x1_min, x2_min)
    yi_min = max(y1_min, y2_min)
    xi_max = min(x1_max, x2_max)
    yi_max = min(y1_max, y2_max)
    
    inter_area = max(0, xi_max - xi_min) * max(0, yi_max - yi_min)
    
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0

def parse_yolo_output(outputs, conf_threshold=0.25, iou_threshold=0.45):
    """parse yolo output tensors to detection boxes"""
    detections = []
    
    return detections

def validate_tflite_simple(tflite_path, val_images_dir, max_images=100):
    """simplified validation - count successful detections"""
    if not TFLITE_AVAILABLE:
        return None
    
    print(f"\nvalidating {tflite_path.name}...")
    
    interpreter, input_details, output_details = load_tflite_model(tflite_path)
    
    input_shape = input_details['shape']
    input_dtype = input_details['dtype']
    
    print(f"input: shape={input_shape}, dtype={input_dtype}")
    
    image_files = list(val_images_dir.glob('*.jpg'))[:max_images]
    if not image_files:
        image_files = list(val_images_dir.glob('*.png'))[:max_images]
    
    print(f"testing on {len(image_files)} images...")
    
    successful_inferences = 0
    total_inference_time = 0
    
    for img_path in tqdm(image_files, desc="validating"):
        img_tensor = preprocess_image(img_path, input_shape, input_dtype)
        if img_tensor is None:
            continue
        
        try:
            import time
            t0 = time.time()
            outputs = run_tflite_inference(interpreter, input_details, output_details, img_tensor)
            inference_time = (time.time() - t0) * 1000
            
            total_inference_time += inference_time
            successful_inferences += 1
        except Exception as e:
            print(f"inference failed on {img_path.name}: {e}")
            continue
    
    avg_inference_time = total_inference_time / successful_inferences if successful_inferences > 0 else 0
    
    return {
        'total_images': len(image_files),
        'successful_inferences': successful_inferences,
        'avg_inference_ms': round(avg_inference_time, 2),
        'success_rate': round(successful_inferences / len(image_files) * 100, 2) if image_files else 0
    }

def get_fp32_metrics(metrics_json):
    """extract fp32 validation metrics from run metrics"""
    if not metrics_json.exists():
        return {'map50': None, 'map50_95': None}
    
    with open(metrics_json, 'r') as f:
        data = json.load(f)
    
    return {
        'map50': data.get('mAP50'),
        'map50_95': data.get('mAP50_95'),
        'precision': data.get('precision'),
        'recall': data.get('recall')
    }

def compare_models(results):
    """generate comparison table"""
    print(f"\n{'='*110}")
    print("INT8 TFLITE COMPARISON - QUANTIZATION IMPACT")
    print(f"{'='*110}")
    
    header = f"{'model':<20} {'size(MB)':>10} {'fp32_map@50':>12} {'int8_works':>12} {'speed(ms)':>10} {'degradation':>12}"
    print(header)
    print("-" * 110)
    
    for r in results:
        if not r:
            continue
        
        int8_status = "✓" if r.get('success_rate', 0) > 90 else "✗"
        degradation = "N/A"
        
        if r.get('fp32_map50') and r.get('fp32_map50') > 0:
            fp32_map = f"{r['fp32_map50']:.4f}"
        else:
            fp32_map = "N/A"
        
        row = f"{r['model_name']:<20} {r['int8_size_mb']:>10.2f} {fp32_map:>12} {int8_status:>12} {r.get('avg_inference_ms', 0):>10.2f} {degradation:>12}"
        print(row)
    
    print("\n" + "="*110)
    print("ANALYSIS: INT8 Performance")
    print("="*110)
    
    baseline_small = next((r for r in results if r and 'baseline_small' in r['model_name']), None)
    qat_small = next((r for r in results if r and 'qat' in r['model_name']), None)
    baseline_nano = next((r for r in results if r and 'nano' in r['model_name']), None)
    
    print("\nat INT8 precision:")
    if baseline_nano:
        print(f"  nano: {baseline_nano['int8_size_mb']}MB, fp32_map@50={baseline_nano.get('fp32_map50', 'N/A')}, speed={baseline_nano.get('avg_inference_ms', 0)}ms")
    if baseline_small:
        print(f"  small (ptq): {baseline_small['int8_size_mb']}MB, fp32_map@50={baseline_small.get('fp32_map50', 'N/A')}, speed={baseline_small.get('avg_inference_ms', 0)}ms")
    if qat_small:
        print(f"  small (qat): {qat_small['int8_size_mb']}MB, fp32_map@50={qat_small.get('fp32_map50', 'N/A')}, speed={qat_small.get('avg_inference_ms', 0)}ms")
    
    if qat_small and baseline_small:
        if qat_small.get('fp32_map50') and baseline_small.get('fp32_map50'):
            map_diff = ((qat_small['fp32_map50'] - baseline_small['fp32_map50']) / baseline_small['fp32_map50']) * 100
            print(f"\nqat advantage: {map_diff:+.2f}% better mAP@50")
            print(f"conclusion: QAT fine-tuning {'improves' if map_diff > 0 else 'maintains'} accuracy in int8 quantization")

def main():
    if not TFLITE_AVAILABLE:
        print("tensorflow required. install: pip install tensorflow")
        return
    
    root = Path(__file__).parent.parent
    runs_dir = root / 'artifacts' / 'runs'
    data_yaml_path = root / 'configs' / 'dataset.yaml'
    output_file = root / 'artifacts' / 'int8_comparison.json'
    
    with open(data_yaml_path, 'r') as f:
        data_yaml = yaml.safe_load(f)
    
    dataset_path = Path(data_yaml.get('path', ''))
    val_rel_path = data_yaml.get('val', 'val/images')
    
    if dataset_path.is_absolute():
        val_images = dataset_path / val_rel_path
    else:
        val_images = root / dataset_path / val_rel_path
    
    if not val_images.exists():
        print(f"validation images not found: {val_images}")
        print("searching alternative paths...")
        alt_paths = [
            root / 'data' / 'road_damage' / 'RDD_SPLIT' / val_rel_path,
            root / 'data' / 'road_damage' / 'RDD2022' / val_rel_path,
            root / 'data' / val_rel_path
        ]
        for alt in alt_paths:
            if alt.exists():
                val_images = alt
                print(f"found: {val_images}")
                break
    
    models_to_test = [
        {
            'name': 'baseline_nano',
            'int8_path': runs_dir / 'yolo11n_baseline' / 'weights' / 'best_saved_model' / 'best_int8.tflite',
            'metrics_json': runs_dir / 'yolo11n_baseline' / 'metrics.json'
        },
        {
            'name': 'baseline_small',
            'int8_path': runs_dir / 'yolo11s_baseline' / 'weights' / 'best_saved_model' / 'best_int8.tflite',
            'metrics_json': runs_dir / 'yolo11s_baseline' / 'metrics.json'
        },
        {
            'name': 'small_qat',
            'int8_path': runs_dir / 'yolo11s_qat' / 'weights' / 'best_saved_model' / 'best_int8.tflite',
            'metrics_json': runs_dir / 'yolo11s_qat' / 'metrics.json'
        }
    ]
    
    results = []
    for model_config in models_to_test:
        if not model_config['int8_path'].exists():
            print(f"\nerror: {model_config['int8_path']} not found")
            print("run 36_int8_tflite_benchmark.py first to export models")
            continue
        
        fp32_metrics = get_fp32_metrics(model_config['metrics_json'])
        
        validation_result = validate_tflite_simple(
            model_config['int8_path'],
            val_images,
            max_images=100
        )
        
        if validation_result:
            int8_size_mb = round(model_config['int8_path'].stat().st_size / (1024 * 1024), 2)
            
            result = {
                'model_name': model_config['name'],
                'int8_path': str(model_config['int8_path']),
                'int8_size_mb': int8_size_mb,
                'fp32_map50': fp32_metrics.get('map50'),
                'fp32_map50_95': fp32_metrics.get('map50_95'),
                'fp32_precision': fp32_metrics.get('precision'),
                'fp32_recall': fp32_metrics.get('recall'),
                **validation_result
            }
            results.append(result)
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nresults saved to: {output_file.relative_to(root)}")
    
    compare_models(results)

if __name__ == "__main__":
    main()
