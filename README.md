# Wildfire Image Classification: From-Scratch CNN vs Keras CNN

## Overview
This project compares two Convolutional Neural Network (CNN) approaches for classifying wildfire-affected regions from satellite imagery:

1. **Custom-built CNN in PyTorch** — All core operations (Conv2D, BatchNorm, MaxPooling, Dense) implemented from scratch for educational and architectural control.
2. **Keras CNN** — Built using TensorFlow/Keras' high-level API for rapid prototyping.

The main goal is to demonstrate that accurate wildfire detection can be achieved using **only RGB imagery** without relying on multispectral or thermal infrared data, while exploring trade-offs between interpretability and development speed.

---

## Motivation
Wildfires cause massive ecological, economic, and human losses every year. Many high-performing detection systems use multispectral or thermal data (e.g., MODIS, VIIRS), which may not always be available in real-time or in resource-constrained environments.  
By using **readily available RGB images**, this project proves that effective detection is possible in low-resource scenarios.

---

## Dataset
**Source:** [Wildfire Prediction Dataset – Kaggle](https://www.kaggle.com/datasets/abdelghaniaaba/wildfire-prediction-dataset)  

- Classes: `nowildfire` (No Fire) and `wildfire` (Fire)
- Balanced dataset with realistic satellite RGB imagery
- Train / Validation / Test split provided


---

## Specifications
- **Image Size:** 128×128 pixels
- **Batch Size:** 32
- **Augmentation:** Random horizontal flips, ±10° rotation (training only)
- **Evaluation Metrics:** Accuracy, Precision, Recall, F1-score, Confusion Matrix, Prediction Grids

---

## Model Architectures

### 1. PyTorch (From Scratch)
- Manual implementations of:
  - Convolution (im2col)
  - Batch Normalization
  - Max Pooling
  - Dense (Fully Connected) Layers
- Architecture:  

    - Conv(32) → BN → ReLU → MaxPool
    - Conv(64) → BN → ReLU → MaxPool
    - Conv(128) → BN → ReLU → MaxPool
    - Conv(256) → BN → ReLU → MaxPool
    - GlobalAveragePooling → Dense(128) → Dropout(0.5) → Dense(1, Sigmoid)


### 2. Keras (Built-in Layers)
- Sequential API with built-in `Conv2D`, `BatchNormalization`, and `MaxPooling2D`
- Same channel configuration and output layers as the PyTorch model

---

## 📊 Results

| Model                  | Accuracy | Precision (Macro) | Recall (Macro) | F1-score (Macro) |
|------------------------|----------|-------------------|----------------|------------------|
| **Self-Made CNN**      | 0.98     | 0.98              | 0.98           | 0.98             |
| **Keras CNN**          | 0.93     | 0.93              | 0.93           | 0.93             |

**Confusion Matrices:**

| Self-Made CNN | Keras CNN |
|---------------|-----------|
| ![PyTorch Confusion Matrix](Images/confusion_matrix.png) | ![Keras Confusion Matrix](Images/confusion_matrix_keras.png) |

**Prediction Grids:**

| Self-Made CNN | Keras CNN |
|---------------|-----------|
| ![PyTorch Grid](Images/grid_self.png) | ![Keras Grid](Images/grid_keras.png) |

---
