# Medical-Image-Segmentation-for-Brain-tumor-detection.
AI-powered Brain Tumor Segmentation using Deep Learning and U-Net architecture on the BraTS 2020 MRI dataset. Built with PyTorch for automated tumor detection, semantic segmentation, overlay visualization, and Dice Score evaluation. Achieved 0.8108 Dice Score with accurate MRI tumor segmentation.
# Brain Tumor Segmentation using U-Net

## Overview

This project implements an AI-powered Brain Tumor Segmentation system using Deep Learning and the U-Net architecture. The model is trained on the BraTS 2020 MRI dataset to automatically detect and segment brain tumor regions from multi-modal MRI scans.

The project uses PyTorch for model development and training, and performs semantic segmentation on MRI slices using a 2D U-Net model.

---

# Features

* Brain Tumor Segmentation using Deep Learning
* U-Net based semantic segmentation
* Multi-modal MRI processing
* Dice Score evaluation
* Overlay visualization of predictions
* Training loss visualization
* GPU accelerated training using CUDA
* Mixed precision training support

---

# Technologies Used

* Python
* PyTorch
* NumPy
* Matplotlib
* OpenCV
* h5py
* tqdm

---

# Dataset

Dataset Used:
BraTS 2020 Brain Tumor MRI Dataset

MRI Modalities:

* FLAIR
* T1
* T1CE
* T2

Dataset Link:
[https://www.kaggle.com/datasets/awsaf49/brats2020-training-data](https://www.kaggle.com/datasets/awsaf49/brats2020-training-data)

---

# Model Architecture

The project uses a 2D U-Net architecture for semantic segmentation.

Architecture Details:

* Encoder-Decoder Structure
* Skip Connections
* Convolution Layers
* Max Pooling
* Up Sampling
* Sigmoid Activation

Input Shape:
(4, 240, 240)

Output:
Tumor Segmentation Mask

---

# Training Configuration

| Parameter      | Value                |
| -------------- | -------------------- |
| Model Type     | 2D U-Net             |
| Epochs         | 10                   |
| Batch Size     | 4                    |
| Learning Rate  | 1e-5                 |
| Optimizer      | Adam                 |
| Loss Functions | Dice Loss + BCE Loss |
| Device         | NVIDIA RTX 4060 GPU  |

---

# Project Results

| Metric                | Result |
| --------------------- | ------ |
| Dice Score            | 0.8108 |
| Final Training Loss   | 0.3709 |
| Segmentation Accuracy | 81.08% |
| Training Stability    | Stable |

The model successfully learned tumor regions and generated accurate segmentation masks with strong overlap to the ground truth.

---

# Project Structure

```text
BrainTumorSegmentation/
│
├── data/
├── brain_dataset.py
├── model.py
├── train.py
├── predict.py
├── overlay.py
├── dice_score.py
├── plot_loss.py
├── requirements.txt
└── README.md
```

---

# Installation

Clone the repository:

```bash
git clone https://github.com/your-username/BrainTumorSegmentation.git
cd BrainTumorSegmentation
```

Create virtual environment:

```bash
python -m venv venv
```

Activate virtual environment:

Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Training the Model

Run:

```bash
python train.py
```

The trained model will be saved as:

```text
unet_brain_final.pth
```

---

# Prediction

Run:

```bash
python predict.py
```

This displays:

* MRI Image
* Ground Truth Mask
* Predicted Mask

---

# Overlay Visualization

Run:

```bash
python overlay.py
```

This visualizes:

* Ground Truth Overlay
* Prediction Overlay

---

# Dice Score Evaluation

Run:

```bash
python dice_score.py
```

Example Output:

```text
Average Dice Score: 0.8108
```

---

# Loss Curve Visualization

Run:

```bash
python plot_loss.py
```

Displays the training loss curve across epochs.

---

# Applications

* Medical Image Analysis
* Brain Tumor Detection
* MRI Scan Segmentation
* Healthcare AI Systems
* Clinical Decision Support Systems

---

# Future Improvements

* 3D U-Net implementation
* Attention U-Net
* Real-time web deployment
* Larger dataset training
* Improved segmentation accuracy
* Transformer-based architectures

---

# References

1. U-Net: Convolutional Networks for Biomedical Image Segmentation
2. BraTS 2020 Brain Tumor Segmentation Challenge
3. PyTorch Official Documentation
4. Medical Image Segmentation using Deep Learning

---

# Author

Adish Varman

Engineering Student | AI & Deep Learning Enthusiast
