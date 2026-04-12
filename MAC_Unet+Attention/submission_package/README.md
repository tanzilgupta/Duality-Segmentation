# Duality AI Off-Road Segmentation - Model Submission

**Final Model Performance:** Mean IoU = **61.40%** on Validation Set

---

## 📋 Quick Start

```bash
# 1. Install environment and dependencies
conda env create -f environment.yml
conda activate unetatt-hackathon

# 2. Train model (optional - best checkpoint already provided)
python scripts/train.py --config configs/full.yaml

# 3. Run predictions on validation/test set
python scripts/predict.py \
  --checkpoint runs/full_attention_unet_20260411_131832/best_checkpoint.pt \
  --data_dir /path/to/test/images \
  --output_dir ./predictions
```

---

## 📁 Submission Package Structure

```
submission_package/
├── README.md                        # This file
├── HACKATHON_REPORT.md             # Detailed analysis & results
├── TRAINING_SUMMARY.txt            # Key metrics summary
│
├── 01_training_validation_loss.png # Training loss curve
├── 02_training_validation_iou.png  # IoU improvement curve
├── 03_sample_*.png                 # Prediction overlays (4 samples)
├── 04_class_performance_iou.png    # Per-class IoU bar chart
│
├── scripts/
│   ├── train.py                    # Training script
│   └── predict.py                  # Inference script
│
├── configs/
│   └── full.yaml                   # Training configuration
│
├── src/unetatt/
│   ├── __init__.py
│   ├── constants.py                # Class definitions
│   ├── data.py                     # Data loading & augmentation
│   ├── model.py                    # U-Net architecture
│   ├── losses.py                   # Loss functions
│   ├── metrics.py                  # Evaluation metrics
│   └── utils.py                    # Utility functions
│
├── runs/full_attention_unet_20260411_131832/
│   ├── best_checkpoint.pt          # Best model weights
│   ├── config.yaml                 # Training config used
│   ├── metrics.csv                 # Per-epoch metrics
│   ├── best_metrics.json           # Best metrics summary
│   └── predictions/                # Prediction visualizations
│
├── environment.yml                 # Conda environment
├── requirements.txt                # Python dependencies
└── README.md (original)            # Dataset documentation
```

---

## ✨ Features

- **Attention U-Net Architecture**: Spatial & channel-wise attention mechanisms
- **Transfer Learning**: EfficientNet-B3 encoder pretrained on ImageNet
- **Hybrid Loss**: Combined CE + Dice + Focal losses for robust training
- **Class Balancing**: Weighted sampling and loss weighting
- **Early Stopping**: Prevents overfitting automatically
- **Apple Silicon Optimized**: Runs on M3/M4 GPUs with MPS backend

---

## 🚀 Installation & Setup

### Step 1: Clone/Download Repository
```bash
cd /path/to/submission
ls -la  # Verify all files present
```

### Step 2: Create Conda Environment
```bash
# Method A: From environment.yml (Recommended)
conda env create -f environment.yml
conda activate unetatt-hackathon

# Method B: Manual installation
conda create -n unetatt-hackathon python=3.11
conda activate unetatt-hackathon
pip install -r requirements.txt
```

### Step 3: Verify Installation
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'MPS Available: {torch.backends.mps.is_available()}')"
```

Expected output (on M3 Mac):
```
PyTorch: 2.x.x
MPS Available: True
```

---

## 🏋️ Training the Model

### Option A: Quick Training (Pre-optimized Config)
```bash
python scripts/train.py --config configs/full.yaml
```

**Configuration Details:**
- Epochs: 20 (early stopping at 6 patience)
- Batch size: 2 (effective 8 with gradient accumulation)
- Learning rate: 0.0003
- Image size: 320×544 (smaller for faster training)
- **Expected time:** 25-35 minutes on M3 GPU

### Option B: Fine-tuning from Checkpoint
```bash
python scripts/train.py \
  --config configs/full.yaml \
  --init-checkpoint runs/full_attention_unet_20260411_131832/best_checkpoint.pt
```

### Training Outputs
After training completes, check `runs/` folder:
```bash
runs/
└── full_attention_unet_<DATE>_<TIME>/
    ├── best_checkpoint.pt          # Best model during training
    ├── last_checkpoint.pt          # Final checkpoint
    ├── config.yaml                 # Config used
    ├── metrics.csv                 # All epoch metrics
    └── best_metrics.json           # Best epoch metrics
```

---

## 🔍 Running Predictions / Testing

### Predict on Validation Set
```bash
python scripts/predict.py \
  --checkpoint runs/full_attention_unet_20260411_131832/best_checkpoint.pt \
  --data_dir /Users/harshsingh/Downloads/Offroad_Segmentation_Training_Dataset/val \
  --output_dir ./validation_predictions \
  --batch_size 2 \
  --num_workers 0
```

### Predict on Test Set
```bash
python scripts/predict.py \
  --checkpoint runs/full_attention_unet_20260411_131832/best_checkpoint.pt \
  --data_dir /Users/harshsingh/Downloads/Offroad_Segmentation_testImages \
  --output_dir ./test_predictions \
  --batch_size 2
```

### Predict on Custom Images
```bash
python scripts/predict.py \
  --checkpoint runs/full_attention_unet_20260411_131832/best_checkpoint.pt \
  --data_dir /path/to/your/images \
  --output_dir ./custom_predictions
```

**Note:** Images should be in folder structure: `data_dir/Color_Images/`

### Prediction Outputs
```bash
output_dir/
├── metrics.json              # Overall IoU and pixel accuracy
├── metrics.txt               # Human-readable metrics
├── raw_ids/                  # Raw class ID masks
├── train_ids/                # Training ID masks
├── color/                    # Color-coded predictions
├── overlays/                 # Predictions overlaid on images
└── comparisons/              # Side-by-side comparisons
```

---

## 📊 Understanding Results

### Metrics File Format (metrics.json)
```json
{
  "mean_iou": 0.614,
  "pixel_accuracy": 0.8662,
  "class_iou": {
    "Trees": 0.8784,
    "Lush Bushes": 0.6688,
    "Dry Grass": 0.6879,
    ...
  }
}
```

### Interpretation
- **Mean IoU**: Average Intersection-over-Union across all classes (target metric)
- **Pixel Accuracy**: % of pixels correctly classified
- **Class IoU**: Performance on each of 10 classes

### Class Reference (10 Classes)
| Index | Name | Color | Best IoU |
|-------|------|-------|----------|
| 0 | Trees | Forest Green | 0.8784 |
| 1 | Lush Bushes | Bright Green | 0.6688 |
| 2 | Dry Grass | Khaki | 0.6879 |
| 3 | Dry Bushes | Brown | 0.4589 |
| 4 | Ground Clutter | Dark Brown | 0.3383 |
| 5 | Flowers | Pink | 0.6229 |
| 6 | Logs | Dark Brown | 0.4278 |
| 7 | Rocks | Gray | 0.3930 |
| 8 | Landscape | Orange Brown | 0.6761 |
| 9 | Sky | Light Blue | 0.9880 |

---

## 🎯 Expected Performance

### Validation Set Results
```
Mean IoU:        0.6140 (61.40%)
Pixel Accuracy:  0.8662 (86.62%)
```

### Per-Class Results
**Strong (IoU > 0.8):**
- Sky: 98.80%
- Trees: 87.84%

**Moderate (IoU 0.6-0.8):**
- Lush Bushes: 66.88%
- Dry Grass: 68.79%
- Landscape: 67.61%
- Flowers: 62.29%

**Weak (IoU < 0.6):**
- Dry Bushes: 45.89%
- Logs: 42.78%
- Rocks: 39.30%
- Ground Clutter: 33.83%

---

## 🛠️ Troubleshooting

### Issue: Out of Memory (OOM) Error
```
RuntimeError: MPS backend out of memory
```
**Solution:**
1. Reduce batch size in config (2 or 1)
2. Increase gradient accumulation steps
3. Reduce image size
4. Restart Python kernel

### Issue: PyTorch MPS Not Available
```
WARNING: MPS is not available
```
**Solution:**
```bash
# Check if PyTorch is properly installed
python -c "import torch; print(torch.backends.mps.is_available())"

# Reinstall PyTorch for M3
conda install pytorch torchvision pytorch-cuda::your_cuda_version -c pytorch -c nvidia
```

### Issue: Data Directory Not Found
```
FileNotFoundError: Dataset directory not found
```
**Solution:**
1. Verify data path is correct
2. Check folder structure: `data_dir/Color_Images/`
3. Verify read permissions: `ls -la /path/to/data`

### Issue: Checkpoint File Not Found
```
FileNotFoundError: No checkpoint at...
```
**Solution:**
1. Use full absolute path to checkpoint
2. Verify file exists: `ls -la /path/to/checkpoint.pt`
3. Check disk space availability

---

## 📈 Training Details

### Configuration Used (best results)
```yaml
Data:
  image_size: [320, 544]
  batch_size: 2
  num_workers: 4
  weighted_sampler: true

Model:
  arch: unet
  encoder: timm-efficientnet-b3
  encoder_weights: imagenet
  attention: scse

Training:
  epochs: 20
  learning_rate: 0.0003
  early_stopping_patience: 6
  gradient_accumulation: 2 (effective batch 4)

Loss:
  type: hybrid
  ce_weight: 1.0
  dice_weight: 0.9
  focal_weight: 0.35
```

### Training Time
- **Total:** ~4 hours 25 minutes (M3 GPU)
- **Per Epoch:** ~60-65 minutes
- **Hardware:** Apple M3 (8GB shared GPU memory)

### Convergence Curve
```
Epoch 1: Train IoU=0.296, Val IoU=0.428
Epoch 2: Train IoU=0.455, Val IoU=0.523
Epoch 3: Train IoU=0.523, Val IoU=0.586
Epoch 4: Train IoU=0.567, Val IoU=0.614 ← Best
```

---

## 🔧 Advanced Usage

### Custom Configuration
```bash
# Edit configs/full.yaml then:
python scripts/train.py --config configs/full.yaml
```

### Batch Prediction
```bash
# Process multiple datasets
for dataset in val test; do
  python scripts/predict.py \
    --checkpoint runs/full_attention_unet_20260411_131832/best_checkpoint.pt \
    --data_dir /path/to/$dataset \
    --output_dir ./predictions_$dataset \
    --batch_size 4
done
```

### Visualize Predictions
```bash
# Check output visualizations
ls -lh ./predictions/overlays/      # Prediction overlays
ls -lh ./predictions/color/         # Color masks
cat ./predictions/metrics.txt       # Metrics summary
```

---

## 📝 Dataset Information

### Training Data Structure
```
Offroad_Segmentation_Training_Dataset/
├── train/
│   ├── Color_Images/          (2,857 images)
│   └── Segmentation/          (2,857 masks)
├── val/
│   ├── Color_Images/          (317 images)
│   └── Segmentation/          (317 masks)
└── test/
    └── Color_Images/          (1,002 images)
```

### Data Characteristics
- Resolution: 960×540 pixels
- Format: PNG (Images: RGB uint8, Masks: uint16)
- Classes: 10 outdoor terrain types
- No train/val/test leakage

---

## 🎓 Model Architecture

```
Input (3 channels)
    ↓
EfficientNet-B3 Encoder (ImageNet pretrained)
    ├─ Block 1 → 40 channels
    ├─ Block 2 → 80 channels
    ├─ Block 3 → 192 channels
    └─ Block 4 → 384 channels
    ↓
Decoder (4 levels)
    └─ + SCSE Attention at each level
    ↓
Output (10 classes)
```

**Total Parameters:** 13,224,000 (~13.2M)

---

## ✅ Verification Checklist

Before submitting, verify:
- [ ] Model checkpoint loads without errors
- [ ] Predictions generate metrics.json
- [ ] Mean IoU ≈ 0.614 (±0.01)
- [ ] Per-class IoU values match report
- [ ] Visualization images generated correctly
- [ ] README can be reproduced end-to-end
- [ ] All required files present in submission

---

## 📞 Support & Documentation

### Additional Resources
- Full Report: See `HACKATHON_REPORT.md`
- Training Summary: See `TRAINING_SUMMARY.txt`
- Visualizations: 
  - `01_training_validation_loss.png`
  - `02_training_validation_iou.png`
  - `03_sample_*.png` (prediction examples)
  - `04_class_performance_iou.png`

### Key Files
- Model weights: `runs/full_attention_unet_20260411_131832/best_checkpoint.pt`
- Training logs: `runs/full_attention_unet_20260411_131832/metrics.csv`
- Configuration: `configs/full.yaml`

---

## 📋 Reproduction Steps (Full)

```bash
# 1. Setup environment
conda env create -f environment.yml
conda activate unetatt-hackathon

# 2. Train model
python scripts/train.py --config configs/full.yaml

# 3. Run predictions
python scripts/predict.py \
  --checkpoint runs/full_attention_unet_*/best_checkpoint.pt \
  --data_dir /path/to/test \
  --output_dir ./predictions

# 4. Verify metrics
cat ./predictions/metrics.txt
```

Expected result: **Mean IoU ≈ 0.614** (within ±0.01)

---

## 📄 Notes

- Model is deterministic with `seed=42`
- Results should be reproducible ±0.01 IoU
- Training time varies by hardware (4h on M3, varies on other GPUs)
- Inference time: ~100ms per image on M3
- For deployment, consider model quantization

---

**Last Updated:** 2026-04-12  
**Model Status:** ✅ Ready for Submission  
**Validated Performance:** Mean IoU 61.40%
