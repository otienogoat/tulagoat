# ResNet Image Classification

A professional Deep Learning project implementing **ResNet** from scratch using **PyTorch**.

The project follows a modular software engineering architecture suitable for research, experimentation, and production deployment.

---

# Features

- ResNet-50 implementation from scratch
- Modular project architecture
- YAML configuration files
- Automatic dataset preprocessing
- Train / Validation / Test splitting
- Checkpoint saving
- Best model saving
- Early stopping
- Learning rate scheduler
- Evaluation metrics
- Single image prediction
- GPU support (CUDA)
- Easily extendable to ResNet101 and ResNet152

---

# Project Structure

```text
Convolutions/
│
├── configs/
│   ├── data.yaml
│   ├── model.yaml
│   └── train.yaml
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── logs/
│
├── models/
│   ├── checkpoints/
│   └── saved_models/
│
├── notebooks/
│
├── outputs/
│   ├── plots/
│   └── predictions/
│
├── src/
│   ├── config.py
│   ├── preprocess.py
│   ├── data_loader.py
│   ├── residual.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── utils.py
│
├── tests/
│
├── requirements.txt
├── README.md
├── .gitignore
└── main.py
```

---

# Dataset

This project was built using the **Dogs vs Cats (PetImages)** dataset.

Dataset Structure

```text
PetImages/

├── Cat/
│   ├── 0.jpg
│   ├── 1.jpg
│   └── ...
│
└── Dog/
    ├── 0.jpg
    ├── 1.jpg
    └── ...
```

The dataset is placed inside

```text
data/raw/
```

Running

```bash
python src/preprocess.py
```

creates

```text
data/processed/

├── train/
├── validation/
└── test/
```

---

# Installation

Clone the repository

```bash
git clone <repository_url>

cd Convolutions
```

Create a virtual environment

Windows

```bash
python -m venv .venv
```

Linux

```bash
python3 -m venv .venv
```

Activate

Windows

```bash
.venv\Scripts\activate
```

Linux

```bash
source .venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Configuration

All project settings are stored inside

```text
configs/
```

## data.yaml

Contains

- Dataset paths
- Dataset split ratios
- Image size
- Batch size
- DataLoader settings

---

## model.yaml

Contains

- Model name
- Input channels
- Number of classes
- Architecture
- Number of residual blocks

---

## train.yaml

Contains

- Epochs
- Learning rate
- Weight decay
- Optimizer
- Scheduler
- Early stopping

---

# Workflow

## Step 1

Download dataset

↓

Place inside

```text
data/raw/
```

---

## Step 2

Preprocess

```bash
python src/preprocess.py
```

---

## Step 3

Train

```bash
python src/train.py
```

---

## Step 4

Evaluate

```bash
python src/evaluate.py
```

---

## Step 5

Predict

```bash
python src/predict.py
```

---

# ResNet Architecture

Input Image

↓

7×7 Convolution

↓

Batch Normalization

↓

ReLU

↓

3×3 Max Pool

↓

Layer 1

↓

Layer 2

↓

Layer 3

↓

Layer 4

↓

Adaptive Average Pooling

↓

Fully Connected Layer

↓

Prediction

---

# Training

The training pipeline includes

- Automatic checkpoint saving
- Best model saving
- Learning rate scheduling
- Early stopping
- GPU acceleration
- Validation after every epoch

---

# Evaluation

The evaluation script computes

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Classification Report

---

# Prediction

Predict a single image

```bash
python src/predict.py
```

Example output

```text
Prediction : Dog

Confidence : 99.34%
```

---

# Requirements

Main libraries

```
torch

torchvision

numpy

Pillow

PyYAML

scikit-learn

tqdm
```

Install

```bash
pip install -r requirements.txt
```

---

# Future Improvements

- Mixed Precision Training (AMP)
- TensorBoard Support
- WandB Integration
- Distributed Multi-GPU Training
- Resume Training
- Model Export to ONNX
- Model Quantization
- Knowledge Distillation
- Automatic Hyperparameter Search
- Vision Transformer (ViT)
- EfficientNet
- DenseNet
- MobileNet

---

# License

This project is released under the MIT License.

---

# Author

**Benedict Omondi**

Electrical & Telecommunication Engineering

Moi University

Deep Learning • Computer Vision • Artificial Intelligence