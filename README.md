# Tea Leaf Disease Detection & Classification using Transfer Learning

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Torchvision](https://img.shields.io/badge/Torchvision-v0.15+-blue?style=flat-square)](https://pytorch.org/vision/stable/index.html)
[![Computer Vision](https://img.shields.io/badge/CV-Classification-green?style=flat-square)](https://en.wikipedia.org/wiki/Computer_vision)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

An end-to-end deep learning project using state-of-the-art Convolutional Neural Networks (CNNs) and transfer learning in **PyTorch** to detect and classify tea leaf diseases. The project classifies tea leaf images into three main categories:
1. **Brown Blight**
2. **White Spot**
3. **Algal Leaf Spot**

Early detection of agricultural crop diseases assists farmers, minimizes yield loss, and automates field-level monitoring.

---

## Features

- **Advanced Transfer Learning Pipelines**:
  - **VGG16 with Batch Normalization (`vgg16_bn`)**: Utilizes frozen ImageNet feature extraction layers paired with a newly initialized, fully trainable, high-capacity classification head (`Linear -> ReLU -> Dropout -> Linear -> ReLU -> Dropout -> Linear`).
  - **ResNet50 (Fine-tuned)**: A partial fine-tuning strategy that freezes early representations while allowing the last residual block (`layer4`) and the custom fully connected head to train, tailoring high-level features directly to the textures and shapes of crop lesions.
- **Robust Image Augmentation System**: Synthesizes a diverse set of training conditions via horizontal and vertical flips, random 20-degree rotations, and dynamic color jittering (adjusting brightness, contrast, and saturation) to make models resilient against variable field lighting.
- **ImageNet Normalization**: Pre-processes training and test subsets using standardized ImageNet channel-wise statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **Mitigating Class Imbalance**: Incorporates class-weighted Cross-Entropy loss metrics during the optimization loop.
- **Learning Schedulers**: Implements modern training strategies like `CosineAnnealingLR` and `StepLR` to dynamically reduce learning rates as training converges.
- **Aesthetic Plotting & Evaluation**: Exports diagnostic plots of training accuracy/loss curves, side-by-side test confusion matrices, and performance metric comparisons (Precision, Recall, F1-Score).

---

## Deep Learning Models

### 1. Model A: VGG16 with Batch Normalization
* **Feature Extractor**: Frozen (`requires_grad = False`) `vgg16_bn` layers.
* **Classifier Head**: Custom 3-layer network:
  ```python
  vgg16.classifier = nn.Sequential(
      nn.Linear(512 * 7 * 7, 4096), nn.ReLU(True), nn.Dropout(0.5),
      nn.Linear(4096, 256), nn.ReLU(True), nn.Dropout(0.4),
      nn.Linear(256, NUM_CLASSES)
  )
  ```
* **Optimization**: Adam (`lr = 1e-3`) with a `CosineAnnealingLR` scheduler.

### 2. Model B: ResNet50 (Fine-tuned)
* **Feature Extractor**: Freezes all convolutional groups except the final residual block (`layer4`).
* **Classifier Head**: Custom 2-layer network:
  ```python
  resnet50.fc = nn.Sequential(
      nn.Linear(in_features, 256), nn.ReLU(inplace=True), nn.Dropout(0.4),
      nn.Linear(256, NUM_CLASSES)
  )
  ```
* **Optimization**: Adam (`lr = 1e-4`) with a step-wise decay scheduler (`StepLR(step_size=7, gamma=0.1)`).

---

## Project Structure

```bash
tea-leaf-disease-transfer-learning/
├── .gitignore                               # Excludes weights, checkpoints, and cache files
├── tea_leaf_disease_transfer_learning.ipynb # Main PyTorch training and evaluation notebook
└── README.md                                # Professional documentation (this file)
```

---

## Getting Started

### Prerequisites
Make sure you have Python 3.8+ installed on your local machine. A CUDA-compatible GPU is recommended but not required.

### Installation & Setup

1. **Clone the Repository**
   ```bash
   git clone https://github.com/VinukaKulathunge/tea-leaf-disease-transfer-learning.git
   cd tea-leaf-disease-transfer-learning
   ```

2. **Create and Activate a Virtual Environment**
   ```bash
   # Windows
   python -m venv venv
   .\venv\Scripts\activate

   # macOS / Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Dependencies**
   It is recommended to install PyTorch according to your local environment (CPU or CUDA). The basic pip command:
   ```bash
   pip install --upgrade pip
   pip install torch torchvision numpy pandas matplotlib scikit-learn jupyter
   ```

4. **Prepare the Dataset**
   The notebook is preconfigured to load dataset folders from a Google Drive folder (`/content/drive/MyDrive/Data_A2`). If running locally:
   - Organize your images under a `Data_A2/` parent directory with sub-folders for each class:
     ```bash
     Data_A2/
     ├── brown blight/
     ├── white spot/
     └── algal leaf/
     ```
   - Update `DATA_DIR` in the second cell of the notebook to point to your local dataset path.

5. **Run the Notebook**
   ```bash
   jupyter notebook tea_leaf_disease_transfer_learning.ipynb
   ```

---

## Outputs & Metrics

Running the full training pipeline yields:
* Custom `sample_images.png` showing the augmentation pipeline.
* Training history plots (`VGG16_curves.png`, `ResNet50_curves.png`).
* Comparative analytics (`comparison_metrics_bar.png`, `confusion_matrices.png`).
* Saved model weights (`vgg16_tea_disease.pth`, `resnet50_tea_disease.pth`).

---

## License
This project is licensed under the MIT License - see the LICENSE file for details.
