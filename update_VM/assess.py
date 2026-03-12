import os
import glob
import random
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import scipy.stats as stats
from sklearn.metrics import r2_score
import rasterio
import re
from tqdm.auto import tqdm

# --- EXPERIMENT TRACKING ---
EXPERIMENT_NAME = "terramind_decoder_run01"
BASE_DIR = "./runs"
EXP_DIR = os.path.join(BASE_DIR, EXPERIMENT_NAME)

# --- CONFIGURATION ---
TEST_TARGETS_DIR = "../../emb2heights/test/test_patches_labels_10m/"
PREDICTIONS_DIR = os.path.join(EXP_DIR, "predictions")
OUTPUT_DIR = os.path.join(EXP_DIR, "assessment_results")

NUM_SAMPLES_VIZ = 10
MAX_SAMPLES = 0
VIZ_MAX_HEIGHT = 30.0  # Used only to clamp the visual colorbar consistently

# --- CHALLENGE SCORING CONSTANTS ---
BUILD_RMSE_RANGE_MAX = 2.5
VEG_RMSE_RANGE_MAX = 4.2


def parse_args():
    parser = argparse.ArgumentParser(description="Assess perfectly aligned TIF predictions against target labels.")
    parser.add_argument("--experiment-name", type=str, default=EXPERIMENT_NAME)
    parser.add_argument("--base-dir", type=str, default=BASE_DIR)
    parser.add_argument("--test-targets-dir", type=str, default=TEST_TARGETS_DIR)
    parser.add_argument("--predictions-dir", type=str, default=PREDICTIONS_DIR)
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--num-samples-viz", type=int, default=NUM_SAMPLES_VIZ)
    parser.add_argument("--max-samples", type=int, default=MAX_SAMPLES)
    return parser.parse_args()


# --- HELPER FUNCTIONS ---
def _normalize_core_id(filename):
    base = os.path.splitext(os.path.basename(filename))[0]
    if base.startswith("label_"): base = base[len("label_"):]
    if base.startswith("pred_"): base = base[len("pred_"):]
    for prefix in ("gee_emb_", "tessera_emb_", "s2_", "s1_"):
        if base.startswith(prefix):
            base = base[len(prefix):]
            break
    if base.endswith("_embedding"): base = base[:-len("_embedding")]
    if base.endswith("_embeddings"): base = base[:-len("_embeddings")]
    base = re.sub(r'_\d{4}$', '', base)
    return base


def make_rgb_composite(bands):
    if bands.shape[0] >= 3:
        rgb = np.moveaxis(bands[:3, :, :].copy(), 0, -1)
        return np.clip(rgb, 0, 1)
    return np.zeros((bands.shape[1], bands.shape[2], 3))


def get_categorical_masks(lc_channels, background_threshold=0.1):
    lc_sum = np.sum(lc_channels, axis=0)
    lc_argmax = np.argmax(lc_channels, axis=0)
    mask_build = (lc_argmax == 0) & (lc_sum > background_threshold)
    mask_veg = (lc_argmax == 1) & (lc_sum > background_threshold)
    mask_water = (lc_argmax == 2) & (lc_sum > background_threshold)
    return mask_build, mask_veg, mask_water


def compute_class_ious(preds, targets, background_threshold=0.1):
    p_lc, t_lc = preds[:3, :, :], targets[:3, :, :]
    p_sum, t_sum = np.sum(p_lc, axis=0), np.sum(t_lc, axis=0)
    p_argmax, t_argmax = np.argmax(p_lc, axis=0), np.argmax(t_lc, axis=0)
    ious = []
    for class_idx in range(3):
        p_mask = (p_argmax == class_idx) & (p_sum > background_threshold)
        t_mask = (t_argmax == class_idx) & (t_sum > background_threshold)
        intersection = np.logical_and(p_mask, t_mask).sum()
        union = np.logical_or(p_mask, t_mask).sum()
        ious.append((intersection + 1e-6) / (union + 1e-6))
    return ious


def rmse_to_score(rmse_value, max_range):
    """Converts a raw RMSE value into a 0.0 to 1.0 score for challenge ranking."""
    normalized = np.clip(rmse_value / max_range, 0.0, 1.0)
    return float(1.0 - normalized)


def save_violin_plots(metrics_dict, output_path):
    data = []
    for key in ['iou_build', 'iou_veg', 'iou_water']:
        for val in metrics_dict[key]:
            data.append({"Metric": "IoU", "Class": key.split('_')[1].capitalize(), "Value": val})
    for key in ['rmse_h_build', 'rmse_h_veg']:
        for val in metrics_dict[key]:
            data.append({"Metric": "RMSE (m)", "Class": key.split('_')[-1].capitalize(), "Value": val})
    if not data: return
    df = pd.DataFrame(data)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    sns.violinplot(data=df[df['Metric'] == 'IoU'], x='Class', y='Value', hue='Class', ax=ax1, palette="muted",
                   inner="quartile", legend=False)
    ax1.set_title("Distribution of Patch-wise IoU (Argmax Class)")
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("IoU Score")
    sns.violinplot(data=df[df['Metric'] == 'RMSE (m)'], x='Class', y='Value', hue='Class', ax=ax2, palette="pastel",
                   inner="quartile", legend=False)
    ax2.set_title("Distribution of Patch-wise Height RMSE (Categorical)")
    ax2.set_ylabel("Meters (m)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close('all')


def save_height_scatter_plots(all_true, all_pred, output_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

    def plot_regression(ax, true, pred, title):
        if len(true) > 0:
            limit = np.percentile(np.concatenate([true, pred]), 95)
            r2 = r2_score(true, pred)
            mask = (true <= limit) & (pred <= limit)
            hb = ax.hexbin(true[mask], pred[mask], gridsize=40, cmap='YlGnBu', mincnt=1)
            plt.colorbar(hb, ax=ax, label='Pixel Count')
            ax.plot([0, limit], [0, limit], color='red', linestyle='--', label='1:1 Line')
            slope, intercept, _, _, _ = stats.linregress(true, pred)
            line_x = np.array([0, limit])
            ax.plot(line_x, slope * line_x + intercept, color='black', label=f'Fit (R²={r2:.2f})')
            ax.set_xlim(0, limit)
            ax.set_ylim(0, limit)
            ax.set_title(
                f"{title}\n(0 to 95th Percentile: {limit:.1f}m)\n$R^2 = {r2:.2f}$ | Bias = {np.mean(pred - true):.2f}m")
            ax.set_xlabel("Reference Height (m)")
            ax.set_ylabel("Predicted Height (m)")
            ax.legend()

    plot_regression(ax1, all_true['build'], all_pred['build'], "Building Height Analysis")
    plot_regression(ax2, all_true['veg'], all_pred['veg'], "Vegetation Height Analysis")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close('all')


# --- MAIN ASSESSMENT SCRIPT ---
def main():
    args = parse_args()

    exp_dir = os.path.join(args.base_dir, args.experiment_name)
    predictions_dir = args.predictions_dir if args.predictions_dir != PREDICTIONS_DIR else os.path.join(exp_dir,
                                                                                                        "predictions")
    output_dir = args.output_dir if args.output_dir != OUTPUT_DIR else os.path.join(exp_dir, "assessment_results")

    os.makedirs(output_dir, exist_ok=True)

    print(f"--- 1. Mapping Predictions to Targets (Experiment: {args.experiment_name}) ---")
    pred_files = glob.glob(os.path.join(predictions_dir, "*.tif"))
    label_files = glob.glob(os.path.join(args.test_targets_dir, "**", "*.tif"), recursive=True)

    label_map = {}
    for f in label_files:
        norm_id = _normalize_core_id(f)
        label_map[norm_id] = f

    matched_pairs = []
    for p_path in pred_files:
        norm_id = _normalize_core_id(p_path)
        if norm_id in label_map:
            matched_pairs.append((p_path, label_map[norm_id], norm_id))

    if args.max_samples > 0:
        matched_pairs = matched_pairs[:args.max_samples]

    print(f"Successfully matched {len(matched_pairs)} pairs for assessment.")
    if len(matched_pairs) == 0:
        print("Error: No matching prediction/label pairs found. Check your directory paths.")
        return

    metrics = {"iou_build": [], "iou_veg": [], "iou_water": [], "rmse_h_build": [], "rmse_h_veg": []}
    scatter_true = {'build': [], 'veg': []}
    scatter_pred = {'build': [], 'veg': []}

    eval_pbar = tqdm(matched_pairs, desc="Assessing")
    for pred_path, tar_path, core_id in eval_pbar:
        # Load Prediction (Now fully in physical units: meters)
        with rasterio.open(pred_path) as src:
            p = src.read().astype(np.float32)
            p = np.nan_to_num(p)

        # Load Ground Truth Label (Already fully in physical units: meters)
        with rasterio.open(tar_path) as src:
            t = src.read().astype(np.float32)
            t = np.nan_to_num(t)

        assert p.shape == t.shape, f"Critical Shape Mismatch: Pred {p.shape} != Target {t.shape} for ID {core_id}."

        iou_b, iou_v, iou_w = compute_class_ious(p, t)
        metrics["iou_build"].append(iou_b)
        metrics["iou_veg"].append(iou_v)
        metrics["iou_water"].append(iou_w)

        m_build, m_veg, _ = get_categorical_masks(t[:3])

        if np.any(m_build):
            true_h, pred_h = t[3][m_build], p[3][m_build]
            metrics["rmse_h_build"].append(np.sqrt(np.mean((pred_h - true_h) ** 2)))
            scatter_true['build'].append(true_h)
            scatter_pred['build'].append(pred_h)

        if np.any(m_veg):
            true_h, pred_h = t[3][m_veg], p[3][m_veg]
            metrics["rmse_h_veg"].append(np.sqrt(np.mean((pred_h - true_h) ** 2)))
            scatter_true['veg'].append(true_h)
            scatter_pred['veg'].append(pred_h)

        eval_pbar.set_postfix(
            iou_b=f"{np.mean(metrics['iou_build']):.3f}",
            iou_v=f"{np.mean(metrics['iou_veg']):.3f}",
            iou_w=f"{np.mean(metrics['iou_water']):.3f}"
        )

        del p, t, m_build, m_veg

    # --- CALCULATE CHALLENGE SCORING METRICS ---
    iou_build_mean = float(np.mean(metrics["iou_build"])) if metrics["iou_build"] else 0.0
    iou_veg_mean = float(np.mean(metrics["iou_veg"])) if metrics["iou_veg"] else 0.0
    iou_water_mean = float(np.mean(metrics["iou_water"])) if metrics["iou_water"] else 0.0

    # If missing height predictions entirely, assign the max penalty RMSE
    rmse_build_mean = float(np.mean(metrics["rmse_h_build"])) if metrics["rmse_h_build"] else BUILD_RMSE_RANGE_MAX
    rmse_veg_mean = float(np.mean(metrics["rmse_h_veg"])) if metrics["rmse_h_veg"] else VEG_RMSE_RANGE_MAX

    score_rmse_build = rmse_to_score(rmse_build_mean, BUILD_RMSE_RANGE_MAX)
    score_rmse_veg = rmse_to_score(rmse_veg_mean, VEG_RMSE_RANGE_MAX)

    final_score = (
            0.25 * iou_build_mean
            + 0.15 * iou_water_mean
            + 0.15 * iou_veg_mean
            + 0.25 * score_rmse_build
            + 0.20 * score_rmse_veg
    )

    summary_text = (
        "--- FINAL TEST SET ASSESSMENT ---\n"
        f"Pairs assessed:                    {len(matched_pairs)}\n"
        f"mIoU Building:                     {iou_build_mean:.4f}\n"
        f"mIoU Vegetation:                   {iou_veg_mean:.4f}\n"
        f"mIoU Water:                        {iou_water_mean:.4f}\n"
        f"RMSE Height (Build):               {rmse_build_mean:.4f} m\n"
        f"RMSE Height (Veg):                 {rmse_veg_mean:.4f} m\n"
        f"RMSE->Score Build (1-rmse/2.3355): {score_rmse_build:.4f}\n"
        f"RMSE->Score Veg (1-rmse/4.1088):   {score_rmse_veg:.4f}\n"
        "\n"
        "Final weighted score =\n"
        "  0.25*mIoU_build + 0.15*mIoU_water + 0.15*mIoU_veg + "
        "0.25*score_rmse_build + 0.20*score_rmse_veg\n"
        f"Final weighted score:              {final_score:.4f}\n"
    )
    print(summary_text)

    with open(os.path.join(output_dir, "test_summary_stats.txt"), "w") as f:
        f.write(summary_text)

    print("Generating Plots...")
    MAX_SCATTER_POINTS = 1_000_000

    for k in scatter_true:
        if len(scatter_true[k]) > 0:
            scatter_true[k] = np.concatenate(scatter_true[k])
            scatter_pred[k] = np.concatenate(scatter_pred[k])

            if len(scatter_true[k]) > MAX_SCATTER_POINTS:
                idx = np.random.choice(len(scatter_true[k]), MAX_SCATTER_POINTS, replace=False)
                scatter_true[k] = scatter_true[k][idx]
                scatter_pred[k] = scatter_pred[k][idx]
        else:
            scatter_true[k], scatter_pred[k] = np.array([]), np.array([])

    save_violin_plots(metrics, os.path.join(output_dir, "metrics_distribution.png"))
    save_height_scatter_plots(scatter_true, scatter_pred, os.path.join(output_dir, "height_regression.png"))

    print("\nGenerating Visualizations...")
    indices_to_viz = random.sample(matched_pairs, min(args.num_samples_viz, len(matched_pairs)))

    for pred_path, tar_path, core_id in tqdm(indices_to_viz, desc="Saving visualizations"):
        with rasterio.open(pred_path) as src:
            out_t = src.read()
        with rasterio.open(tar_path) as src:
            true_np = src.read()

        p_iou_b, p_iou_v, p_iou_w = compute_class_ious(out_t, true_np)
        m_b, _, _ = get_categorical_masks(true_np[:3])
        p_rmse_hb = np.sqrt(np.mean((out_t[3][m_b] - true_np[3][m_b]) ** 2)) if np.any(m_b) else 0.0

        fig, axes = plt.subplots(2, 5, figsize=(25, 12))

        axes[0, 0].imshow(make_rgb_composite(true_np))
        axes[0, 0].set_title("True RGB")
        axes[1, 0].imshow(make_rgb_composite(out_t))
        axes[1, 0].set_title("Pred RGB")

        for c in range(4):
            vmin, vmax = (0, 1) if c < 3 else (0, VIZ_MAX_HEIGHT)
            im_t = axes[0, c + 1].imshow(true_np[c], cmap='viridis', vmin=vmin, vmax=vmax)
            im_p = axes[1, c + 1].imshow(out_t[c], cmap='viridis', vmin=vmin, vmax=vmax)
            plt.colorbar(im_p, ax=axes[1, c + 1], fraction=0.046, pad=0.04)
            axes[0, c + 1].axis('off')
            axes[1, c + 1].axis('off')

        stats_text = f"IoU -> Build: {p_iou_b:.2f} | Veg: {p_iou_v:.2f} | Water: {p_iou_w:.2f}  ||  RMSE -> Build Height: {p_rmse_hb:.2f}m"
        plt.suptitle(f"File: {core_id}\n{stats_text}", fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout(rect=[0, 0.03, 1, 0.93])

        plt.savefig(os.path.join(output_dir, f"eval_{core_id}.png"), bbox_inches='tight', dpi=150)

        plt.close(fig)
        plt.close('all')


if __name__ == "__main__":
    main()