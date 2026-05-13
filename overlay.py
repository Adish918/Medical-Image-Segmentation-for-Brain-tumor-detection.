import torch
import matplotlib.pyplot as plt

from brain_dataset import BrainDataset
from model import UNet

# =========================
# DEVICE
# =========================
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# =========================
# LOAD DATASET
# =========================
dataset = BrainDataset(
    "data/BraTS2020_training_data/content/data",
    limit=10000
)

# =========================
# FIND TUMOR SLICE
# =========================
for i in range(len(dataset)):

    img, mask = dataset[i]

    if mask.sum() > 0:
        print("Tumor slice found:", i)
        break

# =========================
# LOAD MODEL
# =========================
model = UNet().to(device)

model.load_state_dict(
    torch.load("unet_brain_final.pth")
)

model.eval()

# =========================
# PREDICTION
# =========================
img_input = img.unsqueeze(0).to(device)

with torch.no_grad():

    pred = torch.sigmoid(
        model(img_input)
    )[0].cpu()

# =========================
# NUMPY
# =========================
img = img.numpy()
mask = mask.numpy()
pred = pred.numpy()

# =========================
# COMBINE CHANNELS
# =========================
gt = mask.sum(axis=0)

pred_combined = (
    pred.sum(axis=0) > 0.5
)

# =========================
# PLOT
# =========================
plt.figure(figsize=(12,5))

# Ground Truth Overlay
plt.subplot(1,2,1)

plt.title("Ground Truth Overlay")

plt.imshow(img[0], cmap="gray")

plt.imshow(
    gt,
    alpha=0.5,
    cmap="autumn"
)

plt.axis("off")

# Prediction Overlay
plt.subplot(1,2,2)

plt.title("Prediction Overlay")

plt.imshow(img[0], cmap="gray")

plt.imshow(
    pred_combined,
    alpha=0.5,
    cmap="autumn"
)

plt.axis("off")

plt.show()