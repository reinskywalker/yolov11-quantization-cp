"""
Demonstration of Quantization-Aware Training (QAT) Mathematics
Shows the detailed step-by-step process from narrative:
1. Original FP32 weight (1.27)
2. Scale factor & quantization
3. Fake quantization
4. Quantization error feedback
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

class ManualFakeQuantize(nn.Module):
    """
    Manual implementation of Fake Quantization to demonstrate the math
    PyTorch has torch.quantization.FakeQuantize, but we implement manually for clarity
    """
    def __init__(self, scale=0.5, zero_point=0, quant_min=-128, quant_max=127):
        super().__init__()
        self.scale = scale
        self.zero_point = zero_point
        self.quant_min = quant_min
        self.quant_max = quant_max
    
    def forward(self, x):
        """
        Simulate INT8 quantization and dequantization (fake quantization)
        
        Math steps:
        1. x_fp32 / scale = x_float
        2. round(x_float) = x_int8 (simulated)
        3. clamp(x_int8, min, max)
        4. x_int8 * scale = x_fake_quant (back to FP32)
        
        Returns: fake quantized value (FP32) + quantization error
        """
        # Step 1: Scale to INT8 range
        x_scaled = x / self.scale  # e.g., 1.27 / 0.5 = 2.54
        
        # Step 2: Round to integer (simulated INT8)
        x_quantized = torch.round(x_scaled)  # e.g., 2.54 → 3
        
        # Step 3: Clamp to valid INT8 range [-128, 127]
        x_clamped = torch.clamp(x_quantized, self.quant_min, self.quant_max)
        
        # Step 4: Dequantize back to FP32 (fake quantization)
        x_fake_quant = x_clamped * self.scale  # e.g., 3 * 0.5 = 1.5
        
        # Quantization error
        quant_error = x_fake_quant - x  # e.g., 1.5 - 1.27 = 0.23
        
        return x_fake_quant, x_quantized, quant_error

def demonstrate_qat_math():
    """
    Step-by-step demonstration of QAT process from narrative
    """
    print("="*70)
    print("Quantization-Aware Training (QAT) Mathematics Demonstration")
    print("="*70)
    
    # STEP 1: Original FP32 weight (result from backpropagation)
    original_weight = torch.tensor(1.27, dtype=torch.float32)
    print(f"\n[STEP 1] Original FP32 Weight (from training)")
    print(f"  Value: {original_weight.item():.4f}")
    print(f"  Precision: 32-bit floating point")
    print(f"  Context: This weight was learned through backpropagation")
    print(f"           to detect road texture features (aspal)")
    
    # STEP 2: Define scale factor
    scale_factor = 0.5
    print(f"\n[STEP 2] Scale Factor Selection")
    print(f"  Scale: {scale_factor}")
    print(f"  Purpose: Maps FP32 range to INT8 range [-128, 127]")
    
    # STEP 3: Quantization process
    fake_quant = ManualFakeQuantize(scale=scale_factor)
    fake_weight, quantized_int, error = fake_quant(original_weight)
    
    print(f"\n[STEP 3] Quantization Process")
    print(f"  a) Scaling: {original_weight.item():.4f} / {scale_factor} = {(original_weight/scale_factor).item():.4f}")
    print(f"  b) Rounding: {(original_weight/scale_factor).item():.4f} → {quantized_int.item():.0f} (INT8)")
    print(f"  c) Quantized Value: {quantized_int.item():.0f}")
    
    # STEP 4: Fake quantization (de-quantization)
    print(f"\n[STEP 4] Fake Quantization (De-quantization)")
    print(f"  Formula: quantized_value × scale_factor")
    print(f"  Calculation: {quantized_int.item():.0f} × {scale_factor} = {fake_weight.item():.4f}")
    print(f"  Result: {fake_weight.item():.4f} FP32 (simulated INT8 precision)")
    
    # STEP 5: Quantization error
    print(f"\n[STEP 5] Quantization Error")
    print(f"  Formula: fake_quant_value - original_weight")
    print(f"  Calculation: {fake_weight.item():.4f} - {original_weight.item():.4f} = {error.item():.4f}")
    print(f"  Error: {error.item():.4f} (deviation from original)")
    
    # STEP 6: Error feedback in training
    print(f"\n[STEP 6] Error Feedback in QAT Training Loop")
    print(f"  During backpropagation:")
    print(f"    - Gradients computed using fake quantized weights")
    print(f"    - Model learns to compensate for {error.item():.4f} error")
    print(f"    - Other weights adjust to maintain accuracy despite quantization")
    print(f"  Result: Model becomes 'quantization-aware'")
    
    return original_weight, fake_weight, quantized_int, error

def simulate_qat_training_loop():
    """
    Simulate QAT training with error accumulation
    """
    print("\n" + "="*70)
    print("Simulated QAT Training Loop")
    print("="*70)
    
    # Multiple weights to demonstrate
    weights = torch.tensor([1.27, 0.83, -0.45, 2.15, -1.92], dtype=torch.float32)
    scale_factor = 0.5
    fake_quant = ManualFakeQuantize(scale=scale_factor)
    
    print(f"\nOriginal Weights (FP32): {weights.tolist()}")
    
    results = []
    total_error = 0.0
    
    for i, w in enumerate(weights):
        fake_w, quant_int, err = fake_quant(w)
        results.append({
            'original': w.item(),
            'quantized_int': quant_int.item(),
            'fake_quant': fake_w.item(),
            'error': err.item()
        })
        total_error += abs(err.item())
    
    print(f"\n{'Weight':<6} {'Original':<10} {'Scaled':<10} {'INT8':<8} {'Fake Quant':<12} {'Error':<10}")
    print("-" * 70)
    
    for i, res in enumerate(results):
        scaled = res['original'] / scale_factor
        print(f"w[{i}]   {res['original']:>8.4f}   {scaled:>8.4f}   "
              f"{res['quantized_int']:>6.0f}   {res['fake_quant']:>10.4f}   {res['error']:>8.4f}")
    
    print(f"\nTotal Absolute Error: {total_error:.4f}")
    print(f"Average Error per Weight: {total_error/len(weights):.4f}")
    
    print(f"\n[KEY INSIGHT]")
    print(f"  During QAT training, gradients flow through fake quantized weights.")
    print(f"  The model learns that weights will be 'noisy' (quantized),")
    print(f"  and adjusts to maintain accuracy despite this constraint.")
    
    return results

def visualize_quantization_process():
    """
    Visual demonstration of quantization process
    """
    # Generate range of FP32 values
    fp32_values = np.linspace(-3, 3, 100)
    scale_factor = 0.5
    
    # Apply quantization
    quantized = []
    fake_quant_values = []
    
    for val in fp32_values:
        scaled = val / scale_factor
        quant = np.clip(np.round(scaled), -128, 127)
        fake = quant * scale_factor
        
        quantized.append(quant)
        fake_quant_values.append(fake)
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left: FP32 vs Quantized INT8
    axes[0].plot(fp32_values, fp32_values, 'b-', linewidth=2, label='Original FP32', alpha=0.7)
    axes[0].plot(fp32_values, fake_quant_values, 'r--', linewidth=2, label='Fake Quantized (INT8 precision)')
    axes[0].axhline(y=0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
    axes[0].axvline(x=0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
    axes[0].set_xlabel('Original Weight Value (FP32)', fontsize=11)
    axes[0].set_ylabel('Quantized Value', fontsize=11)
    axes[0].set_title('Quantization Effect: FP32 → INT8 → FP32', fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Highlight example point
    example_x = 1.27
    scaled = example_x / scale_factor
    quant = np.clip(np.round(scaled), -128, 127)
    fake = quant * scale_factor
    axes[0].plot(example_x, example_x, 'bo', markersize=10, label='Original: 1.27')
    axes[0].plot(example_x, fake, 'ro', markersize=10, label=f'Quantized: {fake:.2f}')
    axes[0].annotate(f'Error: {fake-example_x:.2f}', 
                    xy=(example_x, (example_x+fake)/2), 
                    xytext=(example_x+0.5, (example_x+fake)/2),
                    arrowprops=dict(arrowstyle='->', color='orange', lw=2),
                    fontsize=10, color='orange', fontweight='bold')
    
    # Right: Quantization error distribution
    errors = np.array(fake_quant_values) - fp32_values
    axes[1].plot(fp32_values, errors, 'orange', linewidth=2)
    axes[1].axhline(y=0, color='k', linestyle='--', linewidth=1)
    axes[1].fill_between(fp32_values, 0, errors, alpha=0.3, color='orange')
    axes[1].set_xlabel('Original Weight Value (FP32)', fontsize=11)
    axes[1].set_ylabel('Quantization Error', fontsize=11)
    axes[1].set_title('Quantization Error Distribution', fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_dir = Path(__file__).parent.parent / 'artifacts' / 'visualizations'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / 'qat_quantization_math.png'
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    
    print(f"\n✓ Visualization saved: {output_path}")

def main():
    """Main demonstration"""
    
    # Part 1: Basic math demonstration
    original, fake, quantized, error = demonstrate_qat_math()
    
    # Part 2: Multiple weights
    results = simulate_qat_training_loop()
    
    # Part 3: Visualization
    print("\n" + "="*70)
    print("Generating Visualization...")
    print("="*70)
    visualize_quantization_process()
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY: QAT Process")
    print("="*70)
    print("""
    1. FORWARD PASS:
       - Original weight (FP32): 1.27
       - Divide by scale (0.5): 1.27 / 0.5 = 2.54
       - Round to INT8: round(2.54) = 3
       - Multiply back (fake quant): 3 × 0.5 = 1.5
    
    2. ERROR INJECTION:
       - Quantization error: 1.5 - 1.27 = 0.23
       - This error is present during forward pass
    
    3. BACKWARD PASS:
       - Gradients computed using fake quantized weights (1.5)
       - Model learns to compensate for quantization noise
       - Other weights adjust to maintain overall accuracy
    
    4. DEPLOYMENT:
       - After training, weights are truly quantized to INT8
       - Model already "knows" how to work with quantized precision
       - Result: 4x speedup with minimal accuracy loss
    
    KEY DIFFERENCE from Post-Training Quantization (PTQ):
    - PTQ: Quantize after training (model never saw quantization noise)
    - QAT: Quantize during training (model adapts to noise) ✓ Better accuracy
    """)
    
    print("✓ QAT mathematics demonstration complete!")

if __name__ == "__main__":
    main()
