import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from brain_dataset import BrainDataset
from model import UNet

# =========================
# DEVICE
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using:", device)

# =========================
# DATASET
# =========================
dataset = BrainDataset(
    "data/BraTS2020_training_data/content/data",
    limit=10000
)

# =========================
# DATALOADER
# =========================
loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

# =========================
# MODEL
# =========================
model = UNet().to(device)

# =========================
# LOSS FUNCTION
# =========================
bce = nn.BCEWithLogitsLoss()

def dice_loss(pred, target, smooth=1e-6):

    pred = torch.sigmoid(pred)

    intersection = (pred * target).sum()

    union = pred.sum() + target.sum()

    dice = (
        (2.0 * intersection + smooth)
        / (union + smooth)
    )

    return 1 - dice

# =========================
# OPTIMIZER
# =========================
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-5
)

# =========================
# MIXED PRECISION
# =========================
scaler = torch.cuda.amp.GradScaler()

# =========================
# TRAINING SETTINGS
# =========================
epochs = 10

loss_history = []

# =========================
# TRAINING LOOP
# =========================
for epoch in range(epochs):

    model.train()

    total_loss = 0

    loop = tqdm(loader)

    for img, mask in loop:

        img = img.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        optimizer.zero_grad()

        # =========================
        # MIXED PRECISION TRAINING
        # =========================
        with torch.cuda.amp.autocast():

            pred = model(img)

            loss = (
                dice_loss(pred, mask)
                + bce(pred, mask)
            )

        # =========================
        # NaN PROTECTION
        # =========================
        if torch.isnan(loss):
            print("NaN loss detected. Skipping batch.")
            continue

        # =========================
        # BACKPROPAGATION
        # =========================
        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        total_loss += loss.item()

        loop.set_description(
            f"Epoch [{epoch+1}/{epochs}]"
        )

        loop.set_postfix(
            loss=loss.item()
        )

    # =========================
    # AVERAGE LOSS
    # =========================
    avg_loss = total_loss / len(loader)

    loss_history.append(avg_loss)

    print(
        f"Epoch {epoch+1}, Avg Loss: {avg_loss:.4f}"
    )

    # =========================
    # SAVE MODEL
    # =========================
    torch.save(
        model.state_dict(),
        "unet_brain_final.pth"
    )

print("Training Completed")

# =========================
# SAVE LOSS HISTORY
# =========================
with open("loss_history.txt", "w") as f:

    for loss in loss_history:
        f.write(f"{loss}\n")

print("Loss history saved")