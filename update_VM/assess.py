import os
import random
import argparse
import signal
import contextlib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import scipy.stats as stats
from sklearn.metrics import r2_score
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

# --- IMPORT FROM CORE MODULES ---
from core.model import build_model
from core.dataset import GeoTesseraDataset, find_file_pairs, HEIGHT_NORM_CONSTANT

# --- CONFIGURATION ---
TEST_EMBEDDINGS_DIR = "../emb2heights/test/test_gee_emb/"
TEST_TARGETS_DIR = "../emb2heights/test/test_patches_labels_10m/"
MODEL_PATH = "./runs/unet_run01_adamw_tversky_3classes/model_last.pth"
OUTPUT_DIR = "./runs/unet_run01_adamw_tversky_3classes/assessment_results/"
NUM_SAMPLES_VIZ = 10
BATCH_SIZE = 1  # Keep at 1 for patch-wise assessment logic
MODEL_TYPE = "auto"  # one of: auto, lightunet, only_decoder, decoder_residual
PATCH_SIZE = 128
MAX_SAMPLES = 0
SAMPLE_TIMEOUT_SEC = 30.0

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


def parse_args():
    parser = argparse.ArgumentParser(description="Assess emb2heights baseline models")
    parser.add_argument("--model-type", type=str, default=MODEL_TYPE, choices=["auto", "lightunet", "only_decoder", "decoder", "decoder_easy", "decoder_residual", "decoder_res", "decoder_deep", "res_decoder"])
    parser.add_argument("--model-path", type=str, default=MODEL_PATH)
    parser.add_argument("--test-embeddings-dir", type=str, default=TEST_EMBEDDINGS_DIR)
    parser.add_argument("--test-targets-dir", type=str, default=TEST_TARGETS_DIR)
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--num-samples-viz", type=int, default=NUM_SAMPLES_VIZ)
    parser.add_argument("--patch-size", type=int, default=PATCH_SIZE)
    parser.add_argument("--max-samples", type=int, default=MAX_SAMPLES, help="0 means use all samples")
    parser.add_argument("--sample-timeout-sec", type=float, default=SAMPLE_TIMEOUT_SEC,
                        help="Skip a sample if processing exceeds this time (0 disables timeout)")
    return parser.parse_args()


class SampleTimeoutError(TimeoutError):
    pass


@contextlib.contextmanager
def sample_timeout(seconds):
    if seconds <= 0:
        yield
        return

    if os.name != "posix":
        yield
        return

    def _handle_timeout(signum, frame):
        raise SampleTimeoutError(f"Sample timed out after {seconds:.1f}s")

    previous_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _handle_timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


# --- HELPER FUNCTIONS ---

def make_rgb_composite(bands):
    """Creates an RGB composite from (Building, Veg, Water) mapped to (R, G, B)."""
    if bands.shape[0] >= 3:
        rgb = np.moveaxis(bands[:3, :, :].copy(), 0, -1)
        return np.clip(rgb, 0, 1)
    return np.zeros((bands.shape[1], bands.shape[2], 3))


def get_categorical_masks(lc_channels, background_threshold=0.1):
    """Returns boolean masks for Build, Veg, and Water based on the dominant class."""
    lc_sum = np.sum(lc_channels, axis=0)
    lc_argmax = np.argmax(lc_channels, axis=0)

    mask_build = (lc_argmax == 0) & (lc_sum > background_threshold)
    mask_veg = (lc_argmax == 1) & (lc_sum > background_threshold)
    mask_water = (lc_argmax == 2) & (lc_sum > background_threshold)

    return mask_build, mask_veg, mask_water


def compute_class_ious(preds, targets, background_threshold=0.1):
    """Computes competitive Argmax IoU for the 3 land cover classes."""
    p_lc = preds[:3, :, :]
    t_lc = targets[:3, :, :]

    p_sum = np.sum(p_lc, axis=0)
    t_sum = np.sum(t_lc, axis=0)

    p_argmax = np.argmax(p_lc, axis=0)
    t_argmax = np.argmax(t_lc, axis=0)

    ious = []
    for class_idx in range(3):
        p_mask = (p_argmax == class_idx) & (p_sum > background_threshold)
        t_mask = (t_argmax == class_idx) & (t_sum > background_threshold)

        intersection = np.logical_and(p_mask, t_mask).sum()
        union = np.logical_or(p_mask, t_mask).sum()

        iou = (intersection + 1e-6) / (union + 1e-6)
        ious.append(iou)

    return ious  # [Build_IoU, Veg_IoU, Water_IoU]


def align_target_to_output(target_batch, output_batch):
    target_h, target_w = target_batch.shape[-2:]
    out_h, out_w = output_batch.shape[-2:]
    if (target_h, target_w) == (out_h, out_w):
        return target_batch
    return F.interpolate(target_batch, size=(out_h, out_w), mode='bilinear', align_corners=False)


def save_violin_plots(metrics_dict, output_path):
    data = []
    for key in ['iou_build', 'iou_veg', 'iou_water']:
        for val in metrics_dict[key]:
            data.append({"Metric": "IoU", "Class": key.split('_')[1].capitalize(), "Value": val})

    for key in ['rmse_h_build', 'rmse_h_veg']:
        for val in metrics_dict[key]:
            data.append({"Metric": "RMSE (m)", "Class": key.split('_')[-1].capitalize(), "Value": val})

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
    plt.close()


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
    plt.close()


# --- MAIN ASSESSMENT SCRIPT ---

def main():
    global TEST_EMBEDDINGS_DIR, TEST_TARGETS_DIR, MODEL_PATH, OUTPUT_DIR, NUM_SAMPLES_VIZ, MODEL_TYPE, PATCH_SIZE, MAX_SAMPLES, SAMPLE_TIMEOUT_SEC
    args = parse_args()
    MODEL_TYPE = args.model_type
    MODEL_PATH = args.model_path
    TEST_EMBEDDINGS_DIR = args.test_embeddings_dir
    TEST_TARGETS_DIR = args.test_targets_dir
    OUTPUT_DIR = args.output_dir
    NUM_SAMPLES_VIZ = args.num_samples_viz
    PATCH_SIZE = args.patch_size
    MAX_SAMPLES = args.max_samples
    SAMPLE_TIMEOUT_SEC = args.sample_timeout_sec

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("--- 1. Setup Data & Model ---")
    pairs = find_file_pairs(TEST_EMBEDDINGS_DIR, TEST_TARGETS_DIR)
    if MAX_SAMPLES > 0:
        pairs = pairs[:MAX_SAMPLES]
    test_ds = GeoTesseraDataset(pairs, patch_size=PATCH_SIZE, is_train=False)  # is_train=False triggers Center Crop
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    sample_img, _ = test_ds[0]
    model, selected_model = build_model(MODEL_TYPE, n_channels=sample_img.shape[0], n_classes=4)
    model = model.to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    print(f"Using model: {selected_model} (input channels={sample_img.shape[0]})")

    # Accumulators
    metrics = {"iou_build": [], "iou_veg": [], "iou_water": [], "rmse_h_build": [], "rmse_h_veg": []}
    scatter_true = {'build': [], 'veg': []}
    scatter_pred = {'build': [], 'veg': []}

    print(f"Assessing {len(pairs)} test samples...")
    skipped_for_timeout = []

    with torch.no_grad():
        eval_pbar = tqdm(test_loader, desc="Assessing", leave=False)
        for i, (imgs, targets) in enumerate(eval_pbar):
            try:
                with sample_timeout(SAMPLE_TIMEOUT_SEC):
                    outputs = model(imgs.to(DEVICE))
                    targets = align_target_to_output(targets.to(DEVICE), outputs)
                    p = outputs.squeeze().detach().cpu().numpy()
                    t = targets.squeeze().cpu().numpy()
            except SampleTimeoutError:
                skipped_for_timeout.append(i)
                eval_pbar.set_postfix(skipped=len(skipped_for_timeout))
                continue

            # --- CRITICAL: UN-NORMALIZE HEIGHT FOR METRICS ---
            p[3] = p[3] * HEIGHT_NORM_CONSTANT
            t[3] = t[3] * HEIGHT_NORM_CONSTANT

            # 1. Competitive Class IoU
            iou_b, iou_v, iou_w = compute_class_ious(p, t)
            metrics["iou_build"].append(iou_b)
            metrics["iou_veg"].append(iou_v)
            metrics["iou_water"].append(iou_w)

            # 2. Categorical Masking for Heights
            m_build, m_veg, _ = get_categorical_masks(t[:3])

            if np.any(m_build):
                true_h, pred_h = t[3][m_build], p[3][m_build]
                metrics["rmse_h_build"].append(np.sqrt(np.mean((pred_h - true_h) ** 2)))
                scatter_true['build'].extend(true_h.tolist())
                scatter_pred['build'].extend(pred_h.tolist())

            if np.any(m_veg):
                true_h, pred_h = t[3][m_veg], p[3][m_veg]
                metrics["rmse_h_veg"].append(np.sqrt(np.mean((pred_h - true_h) ** 2)))
                scatter_true['veg'].extend(true_h.tolist())
                scatter_pred['veg'].extend(pred_h.tolist())

            if len(metrics['iou_build']) > 0:
                eval_pbar.set_postfix(
                    iou_b=f"{np.mean(metrics['iou_build']):.3f}",
                    iou_v=f"{np.mean(metrics['iou_veg']):.3f}",
                    iou_w=f"{np.mean(metrics['iou_water']):.3f}",
                    skipped=len(skipped_for_timeout),
                )

    # --- Print & Save Summary ---
    avg_h_b = np.mean(metrics["rmse_h_build"]) if metrics["rmse_h_build"] else 0
    avg_h_v = np.mean(metrics["rmse_h_veg"]) if metrics["rmse_h_veg"] else 0

    iou_build_mean = np.mean(metrics['iou_build']) if metrics['iou_build'] else 0.0
    iou_veg_mean = np.mean(metrics['iou_veg']) if metrics['iou_veg'] else 0.0
    iou_water_mean = np.mean(metrics['iou_water']) if metrics['iou_water'] else 0.0

    summary_text = (
        "--- FINAL TEST SET ASSESSMENT ---\n"
        f"mIoU Building:         {iou_build_mean:.4f}\n"
        f"mIoU Vegetation:       {iou_veg_mean:.4f}\n"
        f"mIoU Water:            {iou_water_mean:.4f}\n"
        f"RMSE Height (Build):   {avg_h_b:.4f} m\n"
        f"RMSE Height (Veg):     {avg_h_v:.4f} m\n"
    )
    print(summary_text)
    if skipped_for_timeout:
        print(f"Skipped {len(skipped_for_timeout)} sample(s) due to timeout ({SAMPLE_TIMEOUT_SEC:.1f}s): {skipped_for_timeout[:10]}")

    with open(os.path.join(OUTPUT_DIR, "test_summary_stats.txt"), "w") as f:
        f.write(summary_text)
        if skipped_for_timeout:
            f.write(f"Skipped Samples (timeout {SAMPLE_TIMEOUT_SEC:.1f}s): {skipped_for_timeout}\n")

    # Convert scatter lists to arrays
    for k in scatter_true:
        scatter_true[k] = np.array(scatter_true[k])
        scatter_pred[k] = np.array(scatter_pred[k])

    print("Generating Plots...")
    save_violin_plots(metrics, os.path.join(OUTPUT_DIR, "metrics_distribution.png"))
    save_height_scatter_plots(scatter_true, scatter_pred, os.path.join(OUTPUT_DIR, "height_regression.png"))

    # --- Visualizations ---
    print("\nGenerating Visualizations...")
    valid_indices = [idx for idx in range(len(test_ds)) if idx not in skipped_for_timeout]
    if len(valid_indices) == 0:
        print("No valid samples left for visualization after timeout filtering.")
        return
    indices = random.sample(valid_indices, min(NUM_SAMPLES_VIZ, len(valid_indices)))

    viz_pbar = tqdm(indices, desc="Saving visualizations", leave=False)
    for idx in viz_pbar:
        try:
            with sample_timeout(SAMPLE_TIMEOUT_SEC):
                img_t, tar_t = test_ds[idx]
                fname = os.path.basename(pairs[idx][0])

                with torch.no_grad():
                    out_batch = model(img_t.unsqueeze(0).to(DEVICE))
                    tar_batch = align_target_to_output(tar_t.unsqueeze(0).to(DEVICE), out_batch)
                    out_t = out_batch.squeeze().detach().cpu().numpy()
        except SampleTimeoutError:
            continue

        true_np = tar_batch.squeeze().cpu().numpy()

        # UN-NORMALIZE
        out_t[3] = out_t[3] * HEIGHT_NORM_CONSTANT
        true_np[3] = true_np[3] * HEIGHT_NORM_CONSTANT

        # Patch metrics for caption
        p_iou_b, p_iou_v, p_iou_w = compute_class_ious(out_t, true_np)
        m_b, _, _ = get_categorical_masks(true_np[:3])
        p_rmse_hb = np.sqrt(np.mean((out_t[3][m_b] - true_np[3][m_b]) ** 2)) if np.any(m_b) else 0.0

        fig, axes = plt.subplots(2, 5, figsize=(25, 12))

        axes[0, 0].imshow(make_rgb_composite(true_np))
        axes[0, 0].set_title("True RGB Composite")
        axes[1, 0].imshow(make_rgb_composite(out_t))
        axes[1, 0].set_title("Pred RGB Composite")

        for c in range(4):
            vmin, vmax = (0, 1) if c < 3 else (0, HEIGHT_NORM_CONSTANT)  # Heights up to 30m
            im_t = axes[0, c + 1].imshow(true_np[c], cmap='viridis', vmin=vmin, vmax=vmax)
            im_p = axes[1, c + 1].imshow(out_t[c], cmap='viridis', vmin=vmin, vmax=vmax)

            plt.colorbar(im_p, ax=axes[1, c + 1], fraction=0.046, pad=0.04)
            axes[0, c + 1].axis('off')
            axes[1, c + 1].axis('off')

        stats_text = (f"IoU -> Build: {p_iou_b:.2f} | Veg: {p_iou_v:.2f} | Water: {p_iou_w:.2f}  ||  "
                      f"RMSE -> Build Height: {p_rmse_hb:.2f}m")

        plt.suptitle(f"File: {fname}\n{stats_text}", fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout(rect=[0, 0.03, 1, 0.93])

        save_path = os.path.join(OUTPUT_DIR, f"eval_{fname}.png")
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()