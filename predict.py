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
# LOAD MODEL
# =========================
model = UNet().to(device)

model.load_state_dict(
    torch.load("unet_brain_final.pth")
)

model.eval()

# =========================
# GET SAMPLE
# =========================
img, mask = dataset[9000]

img_input = img.unsqueeze(0).to(device)

# =========================
# PREDICTION
# =========================
with torch.no_grad():

    pred = torch.sigmoid(
        model(img_input)
    )[0].cpu()

# =========================
# CONVERT TO NUMPY
# =========================
img = img.numpy()
mask = mask.numpy()
pred = pred.numpy()

# =========================
# COMBINE MASK CHANNELS
# =========================
gt = mask.sum(axis=0)

pred_combined = pred.sum(axis=0)

# =========================
# PLOT RESULTS
# =========================
plt.figure(figsize=(12,4))

# MRI
plt.subplot(1,3,1)
plt.title("MRI Image")
plt.imshow(img[0], cmap="gray")
plt.axis("off")

# Ground Truth
plt.subplot(1,3,2)
plt.title("Ground Truth")
plt.imshow(gt)
plt.axis("off")

# Prediction
plt.subplot(1,3,3)
plt.title("Prediction")
plt.imshow(pred_combined > 0.5)
plt.axis("off")

plt.show()