# Emb2Heights: Urban Structure and Land Cover Prediction

This repository trains a Lightweight U-Net to predict sub-pixel land cover percentages (Building, Vegetation, Water) and continuous structure heights (nDSM) directly from Earth Observation embeddings.

## 🎯 Project Overview
Predicting urban morphology from satellite imagery is challenging because structural footprints (like buildings) are sparse, and height metrics operate on a vastly different scale than land-cover probabilities. 

This project tackles these challenges using:
1.  **Height Normalization**: Heights are scaled down to a 0-1 range during training using a constant (30m) to prevent height gradients from overpowering land-cover classification.
2.  **Tversky Loss**: Heavily penalizes false negatives to force the model to capture sparse building footprints.
3.  **Structure-Boosted Masking**: Height errors are penalized 2x more aggressively on actual building pixels to improve vertical accuracy on solid structures.
4.  **Gradient Stabilization**: Uses `AdamW` with weight decay and Gradient Clipping to prevent training collapse on complex urban patches.

---

## 📂 Repository Structure

The project has been refactored into a modular architecture for easy experimentation:

├── core/                       # Shared logic and classes
│   ├── __init__.py
│   ├── model.py                # LightUNet, DoubleConv, UpsampleBlock
│   ├── dataset.py              # GeoTesseraDataset, pair matching, Normalization
│   └── losses.py               # ImprovedCompositeLoss, Tversky, SSIM, Gradient Loss
│
├── train.py                    # Main training loop with experiment tracking
├── assess.py                   # Comprehensive evaluation and visualization suite
│
├── data/                       # Training & Validation Data
│   ├── gee_emb_aligned_v2/     # Input embeddings (gee_emb_*.tif)
│   └── patches_labels_10m/     # Targets (label_*.tif)
│
└── test/                       # Holdout Test Data
    ├── test_gee_emb/
    └── test_patches_labels_10m/


---

## 🧠 Model & Loss Architecture
* **Architecture**: `LightUNet`. Uses transposed convolutions (Bilinear Upsample + Conv2D) to avoid checkerboard artifacts.
* **Output**: A 4-channel tensor: `[0: % Building, 1: % Veg, 2: % Water, 3: Normalized Height]`.
* **Composite Loss Function**:
    * **MAE**: Background/Foreground split MAE.
    * **SSIM & Gradient Loss**: Enforces sharp structural boundaries on the RGB land-cover channels.
    * **Tversky Loss**: Boosts building recall (Alpha=0.3, Beta=0.7).
    * **Height Boost**: Multiplies height error by 2.0 where building footprint > 10%.

---

## 🚀 How to Run

### 1. Training
Open `train.py` and set your `EXPERIMENT_NAME` (e.g., `unet_run01`). Then run:
python train.py

**What happens:** The script will create a folder in `./runs/<EXPERIMENT_NAME>/`. It will save your hyperparameters to a text file, track validation loss, save the `unet_best.pth` weights, and generate training curves and visual samples.

### 2. Assessment
Update the `MODEL_PATH` in `assess.py` to point to your best `.pth` file, then run:
python assess.py

**What happens:**
The script evaluates the model on the unseen `test/` dataset. It automatically **un-normalizes** the height predictions to calculate real-world physical metrics. It outputs:
* **mIoU**: Using Argmax competitive classification (winner-takes-all per pixel).
* **Masked RMSE**: Calculates height error in **meters**, strictly isolated to where buildings or vegetation actually exist.
* **Violin Plots**: Shows the distribution of patch-wise performance.
* **Hexbin Scatter Plots**: Shows regression accuracy ($R^2$) and bias up to the 95th percentile.

---

## 📊 Data Format Requirements
* **Inputs**: `.tif` files prefixed with `gee_emb_` (Shape: `C x H x W`).
* **Targets**: `.tif` files prefixed with `label_` (Shape: `4 x H x W`).
    * Channels 0, 1, 2 must be fractional percentages (0.0 to 1.0).
    * Channel 3 must be raw nDSM height in meters. (The `Dataset` class automatically scales this by `HEIGHT_NORM_CONSTANT = 30.0`).