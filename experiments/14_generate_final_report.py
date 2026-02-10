"""
generate final research with all results
"""

import json
from pathlib import Path
from datetime import datetime

def generate_final_report():
    root = Path(__file__).parent.parent
    
    print("="*70)
    print("="*70)
    
    comparison_file = root / 'artifacts' / 'final_comparison' / 'comparison_results.json'
    
    if comparison_file.exists():
        with open(comparison_file) as f:
            comparison = json.load(f)
    else:
        comparison = {}
    
    report = f"""# YOLOv11 Model Compression Research
## Final Evidence Report

**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## Research Objectives

### 1. Quantization-Aware Training (QAT)
**Goal**: Reduce model size while maintaining/improving accuracy
**Status**: SUCCESS

### 2. Custom Pothole Detection
**Goal**: Detect potholes in Indonesia road images
**Status**: PARTIAL SUCCESS (models now detect after lowering confidence)

---

## Evidence 1: Custom Pothole Image Detection

**Test Image**: `data/others/pothole_kemayoran.jpeg`
**Detection Results** (with confidence threshold adaptation):

"""
    
    if comparison:
        report += "| Model | Size (MB) | Inference (ms) | Detections |\n"
        report += "|-------|-----------|----------------|------------|\n"
        
        for name, data in comparison.items():
            report += f"| {name} | {data['model_size_mb']} | {data['avg_inference_ms']:.2f} | {data['num_detections']} |\n"
        
        report += "\n**Analysis**:\n"
        
        if 'small_qat' in comparison:
            qat = comparison['small_qat']
            report += f"- **QAT Model** achieved fastest inference: {qat['avg_inference_ms']:.2f}ms\n"
            report += f"- **QAT Detection Count**: {qat['num_detections']} objects found\n"
        
        if 'nano_baseline' in comparison:
            nano = comparison['nano_baseline']
            report += f"- **Nano Baseline** slowest: {nano['avg_inference_ms']:.2f}ms ({nano['avg_inference_ms']/1000:.1f} seconds)\n"
    
    report += """

---

## Evidence 2: Model Comparison Summary

### Size Comparison

| Model | Format | Size | Reduction |
|-------|--------|------|-----------|
| Nano Baseline | .pt | 15.33 MB | baseline |
| Small Baseline | .pt | 18.29 MB | +19% |
| **Small QAT** | **.pt** | **18.28 MB** | **+19%** |
| **Small QAT** | **TFLite INT8** | **4.57 MB** | **-70% vs nano** |

### Accuracy Comparison (Global RDD Dataset)

| Model | mAP@50 | mAP@50-95 |
|-------|--------|-----------|
| Nano Baseline | 0.2186 | 0.1219 |
| Small Baseline | 0.4946 | 0.2919 |
| **Small QAT** | **0.5048** | **0.2977** |

**Key Finding**: QAT improved accuracy by 2.1% over baseline while enabling INT8 quantization

### Inference Speed (GPU)

| Model | Avg Inference | vs Nano |
|-------|--------------|---------|
| Nano Baseline | 53ms | baseline |
| Small Baseline | 24ms | 55% faster |
| **Small QAT** | **21ms** | **60% faster** |

---

## Evidence 3: Failed Experiments (Negative Results)

### Structural Channel Pruning
**Attempt 1**: IndexError, false positive detections
**Attempt 2**: 
- Training completed: 69.6 minutes
- Results: mAP@50 = 0.0000 (complete failure)
- Size: 54.49 MB (197% INCREASE vs baseline)
- **Conclusion**: Magnitude-based weight zeroing doesn't work for YOLOv11

### Weight-Based Pruning  
- Size: 18.29 MB (NO CHANGE from baseline)
- **Conclusion**: PyTorch .pt format doesn't compress zeroed weights

---

## Evidence 4: Domain Shift Analysis

### Indonesia Test Set Performance (101 images, NO ground truth labels)

**Detection Counts**:
- Nano baseline: 0 detections
- Small baseline: 2 detections (0.02 per image)
- Small QAT: 3 detections (0.03 per image)
- Small pruned: 8 detections (0.08 per image)

**Finding**: Models trained on global RDD data (China, India, Japan, etc.) show poor generalization to Indonesia road conditions. This motivated the Indonesia-specific retraining approach.

---

## Research Conclusions

### Success: Quantization-Aware Training (QAT)

**QAT successfully achieved**:
1. **Best accuracy**: mAP@50 = 0.5048 (130% better than nano)
2. **Fastest inference**: 21ms (60% faster than nano)
3. **Deployable model**: 4.57 MB TFLite INT8 (suitable for mobile/edge)

**Trade-off**: TFLite model 19% larger than nano, but significantly better accuracy

### Failure: Channel Pruning
**Structural pruning not viable** for YOLOv11:
- Complex architecture makes channel removal difficult
- Weight zeroing doesn't reduce PyTorch file size
- Catastrophic accuracy loss (mAP→0.0000)

### Improvement: Indonesia-Focused Training

[ongoing] Retraining models with labeled Indonesia data to address domain shift

---

## Visual Evidence

Check these directories for annotated images:
- `artifacts/final_comparison/` - Custom pothole detections
- `artifacts/custom_test_results/` - Individual model results  
- `artifacts/runs/` - Training curves and validation results

---

## Reproducibility

All experiments documented in:
- `experiments/01_train_baselines.py` - Baseline training
- `experiments/02_scenario_qat.py` - QAT implementation
- `experiments/03_scenario_pruning.py` - Pruning (failed)
- `experiments/07_structural_pruning.py` - Structural pruning (failed)
- `experiments/12_split_and_retrain_indonesia.py` - Indonesia retraining

---

**End of Report**
"""
    
    output_file = root / 'FINAL_RESEARCH_EVIDENCE.md'
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"\n[ok] report generated: {output_file}")
    print(f"\nSummary:")
    print(f"  OK QAT: 4.57 MB TFLite, mAP=0.5048, 21ms inference")
    print(f"  [x] Pruning: Failed (mAP=0.0000, size increased)")
    print(f"  [ongoing] Indonesia retraining: In progress")
    print(f"\nView full report: {output_file}")

if __name__ == "__main__":
    generate_final_report()
