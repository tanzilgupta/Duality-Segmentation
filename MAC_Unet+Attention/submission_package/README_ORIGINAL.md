# Offroad Segmentation Hackathon

This workspace is set up for the Duality AI off-road image segmentation task using an Attention U-Net built with `segmentation_models_pytorch`.

## Dataset facts we already verified

- Train images: `2857`
- Validation images: `317`
- Test images: `1002`
- Image size: `960 x 540`
- Masks are `uint16` PNGs with these 10 raw class ids:

| Train Id | Raw Id | Class |
| --- | ---: | --- |
| 0 | 100 | Trees |
| 1 | 200 | Lush Bushes |
| 2 | 300 | Dry Grass |
| 3 | 500 | Dry Bushes |
| 4 | 550 | Ground Clutter |
| 5 | 600 | Flowers |
| 6 | 700 | Logs |
| 7 | 800 | Rocks |
| 8 | 7100 | Landscape |
| 9 | 10000 | Sky |

## Why we are using Miniforge / conda

Your current system Python is `3.13`, and on this machine PyTorch is installed but `torch.backends.mps.is_available()` is `False`.

For Apple GPU training on the M3, use a fresh Python `3.11` conda environment.

## Step 1: install Miniforge

If you do not already have conda:

```bash
brew install --cask miniforge
```

Then restart the terminal in VS Code.

## Step 2: create the environment

From this project folder:

```bash
conda env create -f environment.yml
conda activate unetatt-hackathon
```

Check Apple GPU support:

```bash
python -c "import torch; print(torch.__version__); print('mps:', torch.backends.mps.is_available())"
```

You want the final line to print `mps: True`.

## Step 3: open this folder in VS Code

1. Open `/Users/harshsingh/Desktop/Duality AI Seg Mod`
2. In VS Code, choose the `unetatt-hackathon` interpreter
3. Open a new terminal and run `conda activate unetatt-hackathon`

## Project layout

```text
configs/
  sanity.yaml      # quick subset run
  full.yaml        # stronger full-data run
  full_fast.yaml   # faster U-Net continuation run
  unetplusplus_fast.yaml  # challenger model for the M3 Air
docs/
  experiment_history.md   # saved baseline results for reporting
scripts/
  train.py         # training loop
  predict.py       # validation/test inference + export
src/unetatt/
  constants.py     # class ids and palette
  data.py          # dataset, augmentations, sampler, class weights
  model.py         # Attention U-Net model builder
  losses.py        # CE + Dice + Focal hybrid loss
  metrics.py       # IoU and pixel accuracy
```

## Step 4: run a quick sanity training

This is the first run. It uses a subset, smaller crops, and no pretrained encoder download.

```bash
python scripts/train.py --config configs/sanity.yaml
```

What this gives you:

- a working end-to-end training check
- first validation IoU / pixel accuracy numbers
- saved checkpoints
- saved metric CSV and training curves

All outputs go into:

```text
runs/<experiment_name>_<timestamp>/
```

## Step 5: run predictions on validation or test data

After training finishes, take the `best_checkpoint.pt` path from the run folder and use:

```bash
python scripts/predict.py --checkpoint runs/<run_name>/best_checkpoint.pt --data_dir /Users/harshsingh/Downloads/Offroad_Segmentation_testImages
```

If ground-truth masks are present, the script also computes metrics.

It saves:

- `raw_ids/` -> 16-bit PNG masks with the original raw ids like `100`, `7100`, `10000`
- `train_ids/` -> masks in compact `0..9` training ids
- `color/` -> colorized predictions
- `overlays/` -> prediction overlays on the image
- `comparisons/` -> side-by-side panels

## Step 6: launch the stronger full run

After the sanity run works and your conda environment shows `mps: True`, use:

```bash
python scripts/train.py --config configs/full.yaml
```

## Step 7: challenger model

No extra install is needed for `UnetPlusPlus`; it is already available in the installed `segmentation_models_pytorch` package used by this workspace.

For the M3 Air, the recommended challenger run is:

```bash
python scripts/train.py --config configs/unetplusplus_fast.yaml
```

This challenger setup uses:

- `UnetPlusPlus`
- `timm-efficientnet-b2`
- `scse` attention
- reduced decoder width for a better speed / memory tradeoff on 8 GB RAM

Baseline history from the earlier U-Net runs is preserved in:

```text
docs/experiment_history.md
```

## Recommended strategy for highest score

1. Run `sanity.yaml` first and confirm the pipeline works.
2. Switch to `full.yaml`.
3. If pretrained encoder weights download successfully, keep `encoder_weights: imagenet`.
4. Watch rare-class IoU, especially `Logs`, `Flowers`, and `Rocks`.
5. If memory gets tight on the M3 Air:
   - keep `batch_size: 2`
   - increase `grad_accum_steps`
   - reduce `image_size` to `[352, 608]`

## Notes about the model

The default model is:

- `Unet`
- `timm-efficientnet-b3` encoder
- `scse` decoder attention
- weighted hybrid loss:
  - CrossEntropy
  - Dice
  - Focal

This is a strong, practical baseline for your machine and dataset size.

## Next upgrade ideas after the challenger run

- try test-time augmentation
- train longer with early stopping
- ensemble the best 2 checkpoints
