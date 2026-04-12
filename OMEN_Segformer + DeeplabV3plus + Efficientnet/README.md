# Hackaccino 4.0 - Semantic Segmentation Challenge

## Overview
Semantic segmentation model for multi-class terrain/land-cover segmentation using **DeepLabV3Plus** with a **ResNet50** encoder pretrained on ImageNet.

**Best Validation mIoU: 0.6538** (Epoch 45/50)

---

## Environment Setup

### Requirements
- Python 3.11+ (tested with 3.13)
- CUDA-compatible GPU recommended (works on CPU too, just slower)

### Installation
```bash
# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Install PyTorch (adjust for your CUDA version)
# For CUDA 12.x:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# For CPU only:
pip install torch torchvision

# Install other dependencies
pip install -r requirements.txt
pip install matplotlib
```

### Dependencies (requirements.txt)
- albumentations==2.0.8
- numpy==2.4.4
- opencv-python==4.13.0.92
- segmentation-models-pytorch==0.5.0
- tqdm==4.67.3
- matplotlib (for visualization)

---

## Dataset Structure
```
dataset/
├── train/
│   ├── train/
│   │   ├── rgb/          # 2857 training images
│   │   └── masks/        # 2857 training masks
│   └── val/
│       ├── rgb/          # 317 validation images
│       └── seg/          # 317 validation masks
└── test/
    ├── Color_Images/     # 1002 test images
    └── Segmentation/     # 1002 test masks
```

### Class Mapping (6 classes)
| Pixel Value | Mapped Class | Description |
|-------------|-------------|-------------|
| 0           | 0           | Background  |
| 1           | 1           | Class 1     |
| 2           | 2           | Class 2     |
| 3           | 3           | Class 3     |
| 27          | 4           | Class 4     |
| 39          | 5           | Class 5     |

---

## How to Train

```bash
# Activate virtual environment
.venv\Scripts\activate

# Train the model (50 epochs, early stopping at patience=10)
python train_best.py
```

### Training Configuration (config.py)
| Parameter | Value |
|-----------|-------|
| Model | DeepLabV3Plus |
| Encoder | ResNet50 |
| Pretrained | ImageNet |
| Image Size | 512×512 |
| Batch Size | 8 (GPU) / 4 (CPU) |
| Learning Rate | 3e-4 (OneCycleLR) |
| Epochs | 50 |
| Loss | Dice + Focal |
| Optimizer | AdamW (weight_decay=1e-4) |
| Scheduler | OneCycleLR (cosine annealing) |
| Augmentation | HFlip, VFlip, Affine, Color Jitter, Blur |

---

## How to Test

```bash
# Evaluate on the test set (1002 images)
python test_eval.py
```

This prints per-class IoU, mean IoU (mIoU), and pixel accuracy.

---

## How to Generate Visualizations

```bash
python visualize_results.py
```

Outputs saved to `results/`:
- `training_curves.png` — Loss, mIoU, accuracy, and LR graphs
- `per_class_iou.png` — Per-class IoU throughout training
- `model_fit_analysis.png` — Overfitting/underfitting analysis
- `test_samples.png` — Before/after segmentation on 4 test images

---

## File Structure
```
├── config.py              # All hyperparameters and paths
├── model_factory.py       # Model creation with fallback
├── data_loader.py         # Original dataset class
├── train_best.py          # Optimized training script (main)
├── test_eval.py           # Test set evaluation
├── visualize_results.py   # Generate graphs and sample images
├── test.py                # Single image prediction
├── utils.py               # Augmentation utilities
├── requirements.txt       # Python dependencies
├── checkpoints/
│   ├── best_model.pth     # Best model weights
│   └── training_metrics_best.csv
└── results/               # Generated visualizations
```

---

## Expected Outputs

### Training
- Best model saved to `checkpoints/best_model.pth`
- Per-epoch metrics in `checkpoints/training_metrics_best.csv`
- Console prints loss, mIoU, accuracy, and per-class IoU each epoch

### Testing
```
==================================================
Class                      IoU
--------------------------------------------------
Class 0                  0.XXXX
Class 1                  0.XXXX
...
--------------------------------------------------
Mean IoU (mIoU)          0.XXXX
Pixel Accuracy           0.XXXX
==================================================
```

---

## Results Summary
- **Best Val mIoU**: 0.6538 (Epoch 45)
- **Best Val Accuracy**: 88.5%
- **Training Time**: ~50 epochs on GPU
- **Model Size**: ~107 MB
