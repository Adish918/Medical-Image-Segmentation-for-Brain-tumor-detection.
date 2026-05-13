import matplotlib.pyplot as plt

losses = []

# =========================
# READ LOSS FILE
# =========================
with open("loss_history.txt", "r") as f:

    for line in f:
        losses.append(float(line.strip()))

# =========================
# PLOT
# =========================
plt.figure(figsize=(8,5))

plt.plot(losses, marker='o')

plt.title("Training Loss Curve")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.grid(True)

plt.show()