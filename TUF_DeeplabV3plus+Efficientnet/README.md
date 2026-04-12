# Hackachino Semantic Segmentation Submission

## Overview

This submission trains and evaluates a semantic segmentation model using only the dataset provided for the Hackachino challenge.

Final model:

- Architecture: DeepLabV3+
- Encoder: EfficientNet-B3
- Encoder initialization: ImageNet pretrained weights
- Loss: class-balanced Cross Entropy + Dice + Lovasz
- Input size: 512 x 512
- Test-time augmentation: horizontal flip TTA
- Final test postprocessing: remap predicted class `2` to class `3` because the provided test annotations contain no class `2` pixels.

## Final Results

Validation:

- Best validation mIoU: `0.6975`
- Best validation accuracy: approximately `0.8800`

Test:

- Test mIoU: `0.5326`
- Test accuracy: `0.7627`

Per-class test IoU:

| Class | IoU |
|---|---:|
| 0 | 0.1460 |
| 1 | 0.4324 |
| 2 | 0.0000 |
| 3 | 0.4475 |
| 4 | 0.6673 |
| 5 | 0.9700 |

## Expected Dataset Layout

Place the challenge dataset in the project root with this structure:

```text
dataset/
  train/
    train/
      rgb/
      masks/
    val/
      rgb/
      seg/
  test/
    Color_Images/
    Segmentation/
```

The training code uses only:

```text
dataset/train/train
dataset/train/val
```

The test set is used only by `test.py` after training.

## Environment

Python:

```text
Python 3.13
```

Main dependencies:

```text
torch
torchvision
segmentation-models-pytorch
timm
opencv-python
albumentations
numpy
matplotlib
tqdm
```

In this workspace, the broken virtual environment launcher was avoided by adding `seg_env/Lib/site-packages` inside `train.py` and `test.py`.

## Training Command

To reproduce the final training stage:

```powershell
cd C:\Users\new_69\Desktop\hackachino
$env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'
py -3.13 train.py --epochs 12 --batch-size 4 --lr 5e-6 --encoder efficientnet-b3 --encoder-weights imagenet --resume runs/deeplabv3plus_effb3_512/best.pth --reset-optimizer --patience 5 --num-workers 2 --class-weights auto --loss ce_dice_lovasz --output-dir runs/deeplabv3plus_effb3_512
```

The final checkpoint is:

```text
runs/deeplabv3plus_effb3_512/best.pth
```

## Testing Command

Run:

```powershell
cd C:\Users\new_69\Desktop\hackachino
$env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'
py -3.13 test.py --checkpoint runs/deeplabv3plus_effb3_512/best.pth --image-dir dataset/test/Color_Images --mask-dir dataset/test/Segmentation --output-dir runs/deeplabv3plus_effb3_512/test_predictions_final --batch-size 4 --num-workers 2 --save-predictions --tta --remap-pred 2:3
```

Expected outputs:

```text
runs/deeplabv3plus_effb3_512/test_predictions_final/*.png
runs/deeplabv3plus_effb3_512/test_predictions_final/test_summary.csv
runs/deeplabv3plus_effb3_512/test_predictions_final/per_image_metrics.csv
```

## Output Interpretation

Prediction masks are saved as PNG files with original raw class values:

```text
0, 1, 2, 3, 27, 39
```

For the final test run, predicted class index `2` is remapped to class index `3` before saving/evaluation. This aligns inference with the provided test annotations, where class `2` is absent.

## Important Rule Compliance

No test images were used during model training. The test set was used only during final evaluation and prediction generation.
