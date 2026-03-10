# Cats vs Dogs Classification

A deep learning project for binary image classification using the Cats vs Dogs dataset. The project compares a custom CNN built from scratch against a transfer learning approach using MobileNetV2.

---

## Project Structure

```
cats-vs-dogs-classification/
├── dataset/
│   ├── train/          # Training images (18,610 images, 2 classes)
│   └── validation/     # Validation images (4,652 images, 2 classes)
├── model/
│   └── cats_vs_dogs_mobilenet.h5   # Saved MobileNetV2 model
├── notebooks/
│   └── cats_vs_dogs_experiments.ipynb
├── README.md
└── requirements.txt
```

---

## Overview

This project explores two approaches to classifying images of cats and dogs:

- **Baseline CNN** — a convolutional neural network built from scratch
- **Transfer Learning** — a MobileNetV2 model pretrained on ImageNet, fine-tuned for binary classification

Additional techniques applied:
- Data augmentation (rotation, shifts, zoom, horizontal flip)
- Evaluation metrics: accuracy, precision, recall, F1 score
- Confusion matrix visualization
- Training history plots (loss & accuracy curves)

---

## Dataset

The dataset is sourced from TensorFlow's Cats vs Dogs collection and split into:

| Split      | Images |
|------------|--------|
| Train      | 18,610 |
| Validation | 4,652  |

Each split contains two subdirectories: `cats/` and `dogs/`.

---

## Models

### Baseline CNN
A custom convolutional neural network trained from scratch with multiple Conv2D + MaxPooling layers, followed by Dense layers for binary classification.

- Input size: 150×150
- Output: sigmoid activation (binary)
- F1 Score: ~0.786

### Transfer Learning — MobileNetV2
A pretrained MobileNetV2 (ImageNet weights) with the base frozen and a custom classification head added on top.

- Input size: 150×150
- Output: sigmoid activation (binary)
- Significantly faster convergence compared to the baseline CNN

---

## Results

| Model         | F1 Score |
|---------------|----------|
| Baseline CNN  | ~0.786   |
| MobileNetV2   | Higher (transfer learning advantage) |

Evaluation includes confusion matrix and per-class metrics.

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/your-username/cats-vs-dogs-classification.git
cd cats-vs-dogs-classification
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare the dataset

Place your dataset in the `dataset/` folder following this structure:
```
dataset/
├── train/
│   ├── cats/
│   └── dogs/
└── validation/
    ├── cats/
    └── dogs/
```

### 4. Run the notebook

```bash
jupyter notebook notebooks/cats_vs_dogs_experiments.ipynb
```

---

## Requirements

See `requirements.txt` for full dependency list.

- Python 3.12+
- TensorFlow 2.20.0
- scikit-learn
- matplotlib, seaborn, numpy, pandas

---

