# Emb2Heights: Urban Structure and Land Cover Prediction

This repository trains a model to predict sub-pixel land cover percentages (Building, Vegetation, Water) and continuous structure heights (nDSM) directly from Earth Observation embeddings.

## 🎯 Project Overview
Predicting urban morphology from satellite imagery is challenging because structural footprints (like buildings) are sparse, and height metrics operate on a vastly different scale than land-cover probabilities. 

This project tackles these challenges using:
1.  **Height Normalization**: Heights are scaled down to a 0-1 range during training using a constant (30m) to prevent height gradients from overpowering land-cover classification.
2.  **Tversky Loss**: Heavily penalizes false negatives to force the model to capture sparse building footprints.
3.  **Structure-Boosted Masking**: Height errors are penalized 2x more aggressively on actual building pixels to improve vertical accuracy on solid structures.
4.  **Gradient Stabilization**: Uses `AdamW` with weight decay and Gradient Clipping to prevent training collapse on complex urban patches.

---

## 📂 Repository Structure

The project is organized as follows:

```text
emb2heights_baselines/
├── core/
│   ├── __init__.py
│   ├── model.py        # LightUNet + Decoder model factory
│   ├── dataset.py      # GeoTesseraDataset + embedding/label pairing
│   └── losses.py       # ImprovedCompositeLoss (MAE, SSIM, Grad, Tversky)
├── train.py            # Training entrypoint (CLI-configurable)
├── predict.py          # Inference entrypoint (writes GeoTIFF predictions)
├── assess.py           # Evaluation entrypoint (CLI-configurable)
├── readme.md
└── runs/               # Auto-generated experiment outputs
    └── <experiment_name>/
        ├── model_best.pth
        ├── model_last.pth
        ├── loss_curve.png
        ├── training_params.txt
        ├── visualizations/
        └── assessment_results/
```

Dataset folders are passed via CLI flags (recommended), or left to script defaults.


---

## 🧠 Model & Loss Architecture
* **Architecture**: selectable in `train.py` with `MODEL_TYPE`:
    * `lightunet`: lightweight encoder-decoder with skip connections.
    * `decoder`: transposed-convolution decoder.
    * `decoder_residual`: deeper decoder with residual blocks + global embedding skip fusion (recommended for high-channel embeddings).
    * `auto`: picks `decoder` when input channels are 768, otherwise `lightunet`.
* **Output**: A 4-channel tensor: `[0: % Building, 1: % Veg, 2: % Water, 3: Normalized Height]`.
* **Composite Loss Function**:
    * **MAE**: Background/Foreground split MAE.
    * **SSIM & Gradient Loss**: Enforces sharp structural boundaries on the RGB land-cover channels.
    * **Tversky Loss**: Boosts building recall (Alpha=0.3, Beta=0.7).
    * **Height Boost**: Multiplies height error by 2.0 where building footprint > 10%.

---

## 🚀 How to Run

### 1. Training
You can run training directly from CLI (no file edits needed).

**Example A: default config**
```bash
python train.py
```

**Example B: train `decoder` on GeoAI S2 data**
```bash
python train.py \
    --model-type decoder \
    --train-embeddings-dir /shared/home/vmarsocci/pangaea-bench2.0/data/geoai_challenge/train/terramind_emb_s2 \
    --train-targets-dir /shared/home/vmarsocci/pangaea-bench2.0/data/geoai_challenge/train/patches_labels_10m \
    --test-embeddings-dir /shared/home/vmarsocci/pangaea-bench2.0/data/geoai_challenge/train/terramind_emb_s2 \
    --test-targets-dir /shared/home/vmarsocci/pangaea-bench2.0/data/geoai_challenge/train/patches_labels_10m \
    --experiment-name geoai_decoder_run01 \
    --epochs 10 \
    --batch-size 1 \
    --patch-size 16
```

**`train.py` arguments**
- `--model-type`: `auto` | `lightunet` | `decoder` | `decoder_residual` (also accepts legacy `decoder_easy` and aliases `decoder_res`, `decoder_deep`)
- `--train-embeddings-dir`: path to training embedding `.tif` files
- `--train-targets-dir`: path to training label `.tif` files
- `--test-embeddings-dir`: path used for post-training visualization samples
- `--test-targets-dir`: matching label path for visualization samples
- `--experiment-name`: run folder name under `./runs/`
- `--epochs`: number of training epochs
- `--batch-size`: training/validation batch size
- `--patch-size`: crop size used by dataset loader (train random crop, val/test center crop)

**What happens:** The script will create a folder in `./runs/<EXPERIMENT_NAME>/`. It will save your hyperparameters to a text file, track validation loss, save the `model_best.pth` weights, and generate training curves and visual samples.

### 2. Inference (`predict.py`)
Use this step to generate aligned GeoTIFF predictions from a trained checkpoint.

**Example: generate predictions**
```bash
python predict.py \
    --model-type decoder \
    --model-path ./runs/geoai_decoder_run01/model_best_e1.pth \
    --test-embeddings-dir /shared/home/vmarsocci/pangaea-bench2.0/data/geoai_challenge/test/terramind_test_s2_emb \
    --test-targets-dir /shared/home/vmarsocci/pangaea-bench2.0/data/geoai_challenge/test/test_labels \
    --predictions-dir ./runs/geoai_decoder_run01/predictions \
    --patch-size 16
```

**What happens:**
`predict.py` loads the model checkpoint, runs inference on each aligned embedding/label pair, denormalizes height predictions back to meters (`pred[3] * HEIGHT_NORM_CONSTANT`), and saves `pred_<id>.tif` files.

### 3. Assessment
Assessment is also fully configurable from CLI.

**Example A: assess with defaults**
```bash
python assess.py
```

**Example B: assess a decoder checkpoint on GeoAI S2**
```bash
python assess.py \
    --model-type decoder \
    --model-path ./runs/geoai_decoder_run01/model_best_e1.pth \
    --test-embeddings-dir /shared/home/vmarsocci/pangaea-bench2.0/data/geoai_challenge/train/terramind_emb_s2 \
    --test-targets-dir /shared/home/vmarsocci/pangaea-bench2.0/data/geoai_challenge/train/patches_labels_10m \
    --output-dir ./runs/geoai_decoder_run01/assessment_results \
    --patch-size 16 \
    --max-samples 200 \
    --num-samples-viz 5
```

**`assess.py` arguments**
- `--model-type`: `auto` | `lightunet` | `decoder` | `decoder_residual` (also accepts legacy `decoder_easy` and aliases `decoder_res`, `decoder_deep`)
- `--model-path`: checkpoint `.pth` path
- `--test-embeddings-dir`: path to evaluation embeddings
- `--test-targets-dir`: path to evaluation labels
- `--output-dir`: output folder for metrics and plots
- `--num-samples-viz`: number of qualitative sample plots to save
- `--patch-size`: crop size used by dataset loader during evaluation
- `--max-samples`: evaluate only first `N` pairs (`0` = use all)

**What happens:**
The script evaluates the model on the unseen `test/` dataset. It automatically **un-normalizes** the height predictions to calculate real-world physical metrics. It outputs:
* **mIoU**: Using Argmax competitive classification (winner-takes-all per pixel).
* **Class-conditioned Height RMSE**:
    * **RMSE Height (Build)**: computed on channel 3 only where the **ground-truth argmax class is Building** (with background thresholding).
    * **RMSE Height (Veg)**: computed on channel 3 only where the **ground-truth argmax class is Vegetation** (with background thresholding).
    * No water-height RMSE term is used in the final score.
* **Violin Plots**: Shows the distribution of patch-wise performance.
* **Hexbin Scatter Plots**: Shows regression accuracy ($R^2$) and bias up to the 95th percentile.

### 4. Test a Trained Run
If you already trained a model and want to test that specific run, point `assess.py` to the saved checkpoint.

**Example: test `geoai_decoder_run01`**
```bash
python assess.py \
    --model-type only_decoder \
    --model-path /shared/home/vmarsocci/pangaea-bench2.0/data/geoai_challenge/runs/geoai_decoder_run01/model_best_e1.pth \
    --test-embeddings-dir /shared/home/vmarsocci/pangaea-bench2.0/data/geoai_challenge/test/terramind_test_s2_emb \
    --test-targets-dir /shared/home/vmarsocci/pangaea-bench2.0/data/geoai_challenge/test/test_labels \
    --output-dir /shared/home/vmarsocci/pangaea-bench2.0/data/geoai_challenge/runs/geoai_decoder_run01/assessment_results \
    --patch-size 128 \
    --max-samples 0 \
    --num-samples-viz 10
```

Notes:
- Use `model_best.pth` for best validation checkpoint, or `model_last.pth` for the final epoch checkpoint.
- Set `--max-samples 0` to evaluate all test samples.
- Results are written to `assessment_results/` (summary text + plots + sample visualizations).

### 5. How `assess.py` Works
`assess.py` evaluates prediction GeoTIFFs against ground-truth labels, assuming they are spatially aligned and share the same shape.

1. **Pair matching**
    - Loads all `*.tif` in `predictions/` and labels in `test-targets-dir`.
    - Normalizes IDs (removing prefixes like `pred_`, `label_`, `gee_emb_`) and matches files by core ID.

2. **Per-patch metrics**
        - Computes class IoU for Building, Vegetation, and Water via argmax masks with a background threshold.
        - Builds class masks from the **ground-truth** land-cover channels (not predicted classes).
        - Computes two separate height RMSE metrics in meters on channel 3:
            - `rmse_h_build` on ground-truth building pixels.
            - `rmse_h_veg` on ground-truth vegetation pixels.

3. **Challenge score aggregation**
    - Converts RMSE to bounded scores with class ranges.
    - Computes a weighted final score:
      - `0.25*IoU_build + 0.15*IoU_water + 0.15*IoU_veg + 0.25*score_rmse_build + 0.20*score_rmse_veg`

4. **Outputs written to `output-dir`**
    - `test_summary_stats.txt` with all aggregated metrics.
    - `metrics_distribution.png` (IoU/RMSE violin plots).
    - `height_regression.png` (hexbin scatter + fit, with $R^2$ and bias).
    - Qualitative visualizations `eval_<id>.png` for sampled patches.

---

## 📊 Data Format Requirements
* **Inputs**: `.tif` files prefixed with `gee_emb_` (Shape: `C x H x W`).
* **Targets**: `.tif` files prefixed with `label_` (Shape: `4 x H x W`).
    * Channels 0, 1, 2 must be fractional percentages (0.0 to 1.0).
    * Channel 3 must be raw nDSM height in meters. (The `Dataset` class automatically scales this by `HEIGHT_NORM_CONSTANT = 30.0`).