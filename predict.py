import os
import argparse
import numpy as np
import torch
import rasterio
from tqdm.auto import tqdm

# --- IMPORT FROM CORE MODULES ---
from core.model import build_model
from core.dataset import PixelEmbeddingDataset, LatentTokenDataset, find_file_pairs, _normalize_core_id, \
    HEIGHT_NORM_CONSTANT

# --- EXPERIMENT TRACKING ---
EXPERIMENT_NAME = "terramind_decoder_run01"
BASE_DIR = "./runs"
EXP_DIR = os.path.join(BASE_DIR, EXPERIMENT_NAME)

# --- CONFIGURATION ---
TEST_EMBEDDINGS_DIR = "../../emb2heights/test/terramind_test_s2_emb/"
TEST_TARGETS_DIR = "../../emb2heights/test/test_patches_labels_10m/"
MODEL_PATH = os.path.join(EXP_DIR, "model_best_e1.pth")
PREDICTIONS_DIR = os.path.join(EXP_DIR, "predictions")

MODEL_TYPE = "decoder_residual"
PATCH_SIZE = 256
MAX_SAMPLES = 0

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference and save aligned predictions as TIF")
    parser.add_argument("--experiment-name", type=str, default=EXPERIMENT_NAME)
    parser.add_argument("--base-dir", type=str, default=BASE_DIR)
    parser.add_argument("--model-type", type=str, default=MODEL_TYPE)
    parser.add_argument("--model-path", type=str, default=MODEL_PATH)
    parser.add_argument("--test-embeddings-dir", type=str, default=TEST_EMBEDDINGS_DIR)
    parser.add_argument("--test-targets-dir", type=str, default=TEST_TARGETS_DIR)
    parser.add_argument("--predictions-dir", type=str, default=PREDICTIONS_DIR)
    parser.add_argument("--patch-size", type=int, default=PATCH_SIZE)
    parser.add_argument("--max-samples", type=int, default=MAX_SAMPLES)
    return parser.parse_args()


def main():
    args = parse_args()

    exp_dir = os.path.join(args.base_dir, args.experiment_name)
    model_path = args.model_path if args.model_path != MODEL_PATH else os.path.join(exp_dir, "model_best_e1.pth")
    predictions_dir = args.predictions_dir if args.predictions_dir != PREDICTIONS_DIR else os.path.join(exp_dir,
                                                                                                        "predictions")

    os.makedirs(predictions_dir, exist_ok=True)

    print(f"--- 1. Setup Data & Model (Experiment: {args.experiment_name}) ---")
    pairs = find_file_pairs(args.test_embeddings_dir, args.test_targets_dir)
    if args.max_samples > 0:
        pairs = pairs[:args.max_samples]

    is_lightunet = args.model_type.lower() == "lightunet"
    if is_lightunet:
        test_ds = PixelEmbeddingDataset(pairs, patch_size=args.patch_size, is_train=False)
    else:
        test_ds = LatentTokenDataset(pairs, patch_size=args.patch_size, scale_factor=16, is_train=False)

    sample_img, _ = test_ds[0]
    model, selected_model = build_model(args.model_type, n_channels=sample_img.shape[0], n_classes=4)
    model = model.to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    print(f"Using model: {selected_model} (input channels={sample_img.shape[0]})")

    print(f"Running inference on {len(pairs)} perfectly aligned test samples...")

    with torch.no_grad():
        for i in tqdm(range(len(test_ds)), desc="Predicting"):
            img_tensor, _ = test_ds[i]
            img_batch = img_tensor.unsqueeze(0).to(DEVICE)

            output_batch = model(img_batch)
            pred_np = output_batch.squeeze().cpu().numpy()

            # ---> DENORMALIZE HEIGHT BEFORE SAVING <---
            # Convert normalized model outputs [0, 1.5] back to physical meters [0, 45]
            pred_np[3] = pred_np[3] * HEIGHT_NORM_CONSTANT

            emb_path, tar_path = test_ds.file_pairs[i]
            core_id = _normalize_core_id(emb_path)

            with rasterio.open(tar_path) as src_tar:
                profile = src_tar.profile.copy()

            profile.update(
                dtype=rasterio.float32,
                count=4,
                compress='lzw'
            )

            save_path = os.path.join(predictions_dir, f"pred_{core_id}.tif")
            with rasterio.open(save_path, 'w', **profile) as dst:
                dst.write(pred_np)

    print(f"✅ Full-tile GeoTIFF Predictions saved to {predictions_dir}")


if __name__ == "__main__":
    main()