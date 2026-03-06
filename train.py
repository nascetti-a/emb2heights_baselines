import os
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split


# --- IMPORT FROM CORE MODULES ---
from core.model import LightUNet
from core.dataset import GeoTesseraDataset, find_file_pairs, HEIGHT_NORM_CONSTANT
from core.losses import ImprovedCompositeLoss

# --- CONFIGURATION ---
TRAIN_EMBEDDINGS_DIR = "../emb2heights/data/gee_emb_aligned_v2"
TRAIN_TARGETS_DIR = "../emb2heights/data/patches_labels_10m"

TEST_EMBEDDINGS_DIR = "../emb2heights/test/test_gee_emb/"
TEST_TARGETS_DIR = "../emb2heights/test/test_patches_labels_10m/"

BATCH_SIZE = 16
WEIGHT_DECAY = 1e-4
EPOCHS = 30
LEARNING_RATE = 0.5e-4
VAL_SPLIT = 0.2

# Loss Weights: [MAE, SSIM, Gradient, Structure/Tversky]
LAMBDAS = [1.0, 0.5, 0.1, 2.0]

RANDOM_SEED = 42
VIZ_OUTPUT_DIR = "./results_viz_unet"

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

# Set seeds for reproducibility
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)


def visualize_results(model, dataset, num_samples=3):
    """Generates sample visualizations from the dataset."""
    os.makedirs(VIZ_OUTPUT_DIR, exist_ok=True)
    model.eval()

    indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
    target_names = ["% Building", "% Vegetation", "% Water", "nDSM Height (m)"]

    with torch.no_grad():
        for i, idx in enumerate(indices):
            img_tensor, target_tensor = dataset[idx]

            input_batch = img_tensor.unsqueeze(0).to(DEVICE)
            output_batch = model(input_batch)

            pred = output_batch.squeeze().cpu().numpy()
            true = target_tensor.cpu().numpy()

            # --- UN-NORMALIZE HEIGHT FOR VISUALIZATION ---
            pred[3] = pred[3] * HEIGHT_NORM_CONSTANT
            true[3] = true[3] * HEIGHT_NORM_CONSTANT

            fig, axes = plt.subplots(2, 4, figsize=(20, 10))
            for c in range(4):
                # Height channel bounds set dynamically or clamped for viz
                vmin, vmax = (0, 1) if c < 3 else (0, HEIGHT_NORM_CONSTANT)

                axes[0, c].imshow(true[c], cmap='viridis', vmin=vmin, vmax=vmax)
                axes[0, c].set_title(f"True {target_names[c]}")
                axes[0, c].axis('off')

                axes[1, c].imshow(pred[c], cmap='viridis', vmin=vmin, vmax=vmax)
                axes[1, c].set_title(f"Pred {target_names[c]}")
                axes[1, c].axis('off')

            plt.suptitle(f"U-Net Prediction (Sample {i})")
            plt.tight_layout()
            plt.savefig(os.path.join(VIZ_OUTPUT_DIR, f"unet_viz_{i}.png"))
            plt.close()
            print(f"Saved visualization for sample {i}")


def main():
    print("--- 1. Data Setup ---")
    all_train_pairs = find_file_pairs(TRAIN_EMBEDDINGS_DIR, TRAIN_TARGETS_DIR)

    # Split 80/20 for Train/Val
    train_pairs, val_pairs = train_test_split(
        all_train_pairs, test_size=VAL_SPLIT, random_state=RANDOM_SEED
    )

    test_pairs = find_file_pairs(TEST_EMBEDDINGS_DIR, TEST_TARGETS_DIR)

    print(f"Training pairs: {len(train_pairs)} | Validation pairs: {len(val_pairs)} | Test pairs: {len(test_pairs)}")

    train_ds = GeoTesseraDataset(train_pairs, is_train=True)
    val_ds = GeoTesseraDataset(val_pairs, is_train=False)
    test_ds = GeoTesseraDataset(test_pairs, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    sample_img, _ = train_ds[0]
    n_channels = sample_img.shape[0]
    print("Number of bands: ", n_channels)
    n_classes = 4

    print("--- 2. Model Init ---")
    model = LightUNet(n_channels, n_classes).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, verbose=True)

    # Load the Improved Loss Function
    criterion = ImprovedCompositeLoss(lambdas=LAMBDAS).to(DEVICE)

    print(f"Starting training on {DEVICE}...")

    train_losses, val_losses = [], []
    best_val_loss = float('inf')

    # --- TRAINING LOOP ---
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0

        for imgs, targets in train_loader:
            imgs, targets = imgs.to(DEVICE), targets.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(imgs)

            loss, _, _, _, _ = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)

        epoch_loss = running_loss / len(train_ds)
        train_losses.append(epoch_loss)

        # --- VALIDATION LOOP ---
        model.eval()
        val_running_loss = 0.0
        val_components = torch.zeros(4).to(DEVICE)  # MAE, SSIM, GRAD, TVERSKY

        with torch.no_grad():
            for imgs, targets in val_loader:
                imgs, targets = imgs.to(DEVICE), targets.to(DEVICE)
                outputs = model(imgs)

                loss, l_mae, l_ssim, l_grad, l_tversky = criterion(outputs, targets)
                val_running_loss += loss.item() * imgs.size(0)

                bs = imgs.size(0)
                val_components[0] += l_mae * bs
                val_components[1] += l_ssim * bs
                val_components[2] += l_grad * bs
                val_components[3] += l_tversky * bs

        epoch_val_loss = val_running_loss / len(val_ds)
        epoch_comp = val_components / len(val_ds)
        val_losses.append(epoch_val_loss)

        scheduler.step(epoch_val_loss)

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), "unet_best.pth")
            print(f"   >> Model Saved! (New Best Val Loss: {best_val_loss:.4f})")

        print(f"Epoch {epoch + 1}/{EPOCHS} | Train: {epoch_loss:.4f} | Val: {epoch_val_loss:.4f}")
        print(
            f"   >> Val Breakdown: MAE:{epoch_comp[0]:.3f} | SSIM:{epoch_comp[1]:.3f} | Grad:{epoch_comp[2]:.3f} | Tversky(Build):{epoch_comp[3]:.3f}")

    print("--- 3. Saving & Visualizing ---")
    torch.save(model.state_dict(), "unet_last.pth")

    # Plot loss curve
    plt.figure()
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title("Training Loss Curve")
    plt.legend()
    plt.savefig("loss_curve.png")

    # Visualize with best weights
    model.load_state_dict(torch.load("unet_best.pth", map_location=DEVICE))
    visualize_results(model, test_ds, num_samples=5)


if __name__ == "__main__":
    main()