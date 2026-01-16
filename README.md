
# YOLOv11 Optimization (QAT & Channel Prune)

This repository focused on optimizing the YOLOv11 model for road damage detection. The main objective is performance engineering through **channel pruning** and **quantization-aware training (QAT)** to produce a lightweight model while maintaining high detection accuracy.

The goal is to reduce inference latency on resource-constrained devices such as laptops and edge devices.

## Environment Setup

To avoid dependency conflicts, it is recommended to use a fresh virtual environment. Python 3.9 or 3.10 is recommended.

```bash
# create virtual environment
python -m venv venv

# activate (Windows)
venv\Scripts\activate

# install dependencies
pip install -r requirements.txt
```