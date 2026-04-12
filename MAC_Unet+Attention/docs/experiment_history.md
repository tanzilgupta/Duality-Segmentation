# Experiment History

This note preserves the current training trail before switching from `Unet` to `UnetPlusPlus`.

## Dataset

- Train: `2857`
- Validation: `317`
- Test: `1002`
- Classes: `10`

## Baseline 1: sanity Attention U-Net

- Run folder: `/Users/harshsingh/Desktop/Duality AI Seg Mod/runs/sanity_attention_unet_20260411_130735`
- Config: `/Users/harshsingh/Desktop/Duality AI Seg Mod/configs/sanity.yaml`
- Result after 2 epochs:
  - Validation mIoU: `0.2131`
  - Validation pixel accuracy: `0.8117`

Purpose:

- prove the training pipeline worked on Apple M3 with `mps`
- validate the dataset mapping and artifact saving

## Baseline 2: full Attention U-Net

- Run folder: `/Users/harshsingh/Desktop/Duality AI Seg Mod/runs/full_attention_unet_20260411_131832`
- Config: `/Users/harshsingh/Desktop/Duality AI Seg Mod/configs/full.yaml`
- Best observed validation result:
  - Epoch `4`
  - Validation mIoU: `0.6140`
  - Validation pixel accuracy: `0.8662`

## Baseline 3: fast continuation Attention U-Net

- Run folder: `/Users/harshsingh/Desktop/Duality AI Seg Mod/runs/full_fast_attention_unet_20260411_202023`
- Config: `/Users/harshsingh/Desktop/Duality AI Seg Mod/configs/full_fast.yaml`
- Best observed validation result so far:
  - Epoch `5`
  - Validation mIoU: `0.6481`
  - Validation pixel accuracy: `0.8773`

Interpretation:

- the faster setup improved validation mIoU beyond the original full run
- the model family is capable, but test-time transfer to rare classes is still weak

## Test result from the original full Attention U-Net checkpoint

- Checkpoint tested:
  `/Users/harshsingh/Desktop/Duality AI Seg Mod/runs/full_attention_unet_20260411_131832/best_checkpoint.pt`
- Prediction folder:
  `/Users/harshsingh/Desktop/Duality AI Seg Mod/runs/full_attention_unet_20260411_131832/predictions`
- Test result:
  - Mean IoU: `0.2878`
  - Pixel accuracy: `0.6601`

Weak classes on test:

- `Lush Bushes`
- `Ground Clutter`
- `Flowers`
- `Logs`

Strong classes on test:

- `Sky`
- `Landscape`
- `Trees`

## Why switch to UnetPlusPlus now

Reason for the challenger run:

- keep encoder-decoder style segmentation that fits the hardware
- strengthen feature reuse through nested skip paths
- improve fine detail and harder boundaries without jumping to a much heavier transformer stack

## Challenger run

- New config:
  `/Users/harshsingh/Desktop/Duality AI Seg Mod/configs/unetplusplus_fast.yaml`
- Target:
  faster than the original 30-epoch full run
- Priority metric:
  mean IoU, especially on rare and mid-frequency classes
