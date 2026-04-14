# Image2Image Baseline

This is a small baseline for the Hugging Face dataset you shared:

- Train input: `train/train/NoisyLR/*.npy`
- Train target: `train/train/GT/*.npy`
- Test input: `Test_NoisyLR/NoisyLR/*.npy`

The dataset behaves like a paired grayscale restoration task:

- input shape: `128x128`
- target shape: `256x256`
- task: `x2 super-resolution + denoising`

## What the baseline does

- Uses synchronized flips and `90°` rotations only
- Holds out part of the 3200 training pairs for validation
- Uses a bicubic-upsampled residual network as a simple baseline
- Trains with `L1` or `Charbonnier`, plus optional `SSIM`
- Reports validation `PSNR` and `SSIM`
- Exports a `submission.csv` with `id,npy_base64`

## 1. Download and extract the dataset

```powershell
python download_dataset.py --extract-dir data
```

Expected extracted root:

```text
data/
  train/train/NoisyLR/*.npy
  train/train/GT/*.npy
  Test_NoisyLR/NoisyLR/*.npy
```

## 2. Train

```powershell
python train.py --data-dir data --output-dir runs/baseline --epochs 40 --batch-size 16
```

Useful options:

- `--base-loss charbonnier`
- `--ssim-weight 0.1`
- `--val-ratio 0.1`
- `--features 64`
- `--blocks 8`

Outputs:

- `runs/baseline/config.json`
- `runs/baseline/history.json`
- `runs/baseline/last.pt`
- `runs/baseline/best.pt`

## 3. Predict and build submission

```powershell
python predict.py --data-dir data --checkpoint runs/baseline/best.pt --submission-path submission.csv
```

Optional:

```powershell
python predict.py --data-dir data --checkpoint runs/baseline/best.pt --submission-path submission.csv --prediction-dir preds
```

If the challenge later gives you a full template submission file with fixed row IDs:

```powershell
python predict.py --data-dir data --checkpoint runs/baseline/best.pt --submission-path submission.csv --template-submission sample_submission.csv
```

## Recommended next upgrades

This baseline is meant to get you running fast. For stronger results, the next steps are:

1. Swap the model to `SwinIR` or `Restormer`.
2. Use `Charbonnier + SSIM` instead of pure `L1`.
3. Add EMA and test-time augmentation.
4. Tune capacity after you confirm the submission format.
5. Keep augmentations conservative because this is paired restoration, not classification.
