import os
import glob
import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

# Single Source of Truth for Height Scaling
HEIGHT_NORM_CONSTANT = 30.0


def _embedding_core_id(filename):
    base_name = os.path.splitext(os.path.basename(filename))[0]
    for prefix in ("gee_emb_", "tessera_emb_", "s2_", "s1_"):
        if base_name.startswith(prefix):
            base_name = base_name[len(prefix):]
            break
    if base_name.endswith("_embedding"):
        base_name = base_name[:-len("_embedding")]
    if base_name.endswith("_embeddings"):
        base_name = base_name[:-len("_embeddings")]
    return base_name


def _label_core_id(filename):
    base_name = os.path.splitext(os.path.basename(filename))[0]
    if base_name.startswith("label_"):
        base_name = base_name[len("label_"):]
    return base_name


def find_file_pairs(emb_dir, tar_dir):
    """Matches embedding TIFs with target label TIFs based on normalized core ID."""
    pairs = []
    emb_files = glob.glob(os.path.join(emb_dir, "**", "*.tif"), recursive=True)
    label_files = glob.glob(os.path.join(tar_dir, "**", "label_*.tif"), recursive=True)

    label_map = {}
    for label_path in label_files:
        label_map[_label_core_id(label_path)] = label_path

    for emb_file in emb_files:
        core_id = _embedding_core_id(emb_file)
        label_path = label_map.get(core_id)
        if label_path is not None:
            pairs.append((emb_file, label_path))

    return pairs

# def find_file_pairs(emb_dir, tar_dir):
#     """Matches embedding TIFs with target label TIFs based on core ID."""
#     pairs = []
#     emb_files = glob.glob(os.path.join(emb_dir, "**", "gee_emb_*.tif"), recursive=True)
#
#     for emb_file in emb_files:
#         filename = os.path.basename(emb_file)
#         if filename.startswith("gee_emb_"):
#             base_name = os.path.splitext(filename)[0]
#             core_id = base_name.replace("gee_emb_", "")
#
#             label_pattern = os.path.join(tar_dir, f"label_{core_id}_*.tif")
#             matching_labels = glob.glob(label_pattern)
#
#             for label_path in matching_labels:
#                 pairs.append((emb_file, label_path))
#
#     return pairs


class GeoTesseraDataset(Dataset):
    def __init__(self, file_pairs, patch_size=128, is_train=True):
        self.file_pairs = file_pairs
        self.patch_size = patch_size
        self.is_train = is_train

    def __len__(self):
        return len(self.file_pairs)

    def __getitem__(self, idx):
        emb_path, tar_path = self.file_pairs[idx]

        with rasterio.open(emb_path) as src:
            image = src.read().astype(np.float32)

        with rasterio.open(tar_path) as src:
            target = src.read().astype(np.float32)

        image = np.nan_to_num(image)
        target = np.nan_to_num(target)

        # --- NORMALIZATION ---
        # Scale height (Channel 3) down by 30 meters
        target[3, :, :] = target[3, :, :] / HEIGHT_NORM_CONSTANT
        # Clamp to ensure anomalies don't push the normalized value above 1.5 (45 meters max limit)
        target[3, :, :] = np.clip(target[3, :, :], 0.0, 1.5)

        # --- PADDING ---
        c, h, w = image.shape
        if h < self.patch_size or w < self.patch_size:
            pad_h = max(0, self.patch_size - h)
            pad_w = max(0, self.patch_size - w)
            image = np.pad(image, ((0, 0), (0, pad_h), (0, pad_w)), mode='reflect')
            target = np.pad(target, ((0, 0), (0, pad_h), (0, pad_w)), mode='reflect')
            h, w = image.shape[1], image.shape[2]

        # --- CROPPING ---
        if self.is_train:
            top = np.random.randint(0, h - self.patch_size + 1)
            left = np.random.randint(0, w - self.patch_size + 1)
        else:
            top = (h - self.patch_size) // 2
            left = (w - self.patch_size) // 2

        image = image[:, top:top + self.patch_size, left:left + self.patch_size]
        target = target[:, top:top + self.patch_size, left:left + self.patch_size]

        return torch.from_numpy(image), torch.from_numpy(target)