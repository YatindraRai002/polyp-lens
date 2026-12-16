# PolypLens 🩺

**Automated Polyp Segmentation in Colonoscopy Images with Failure & Robustness Analysis**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-ff4b4b?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Dataset](https://img.shields.io/badge/Dataset-Kvasir--SEG-0d9488)](https://datasets.simula.no/kvasir-seg/)

> **TL;DR:** A U-Net (ResNet34 ImageNet encoder) trained on Kvasir-SEG achieves **0.856 test Dice**, but stress-testing reveals severe sensitivity to additive Gaussian noise (**−0.241 Dice drop**) and high per-image variance. Includes a clean Streamlit UI.

---

## 📌 Overview

Colorectal polyps are precursors to colorectal cancer, but they are frequently missed during colonoscopy due to low contrast, small size, and occlusion. 

This project builds a pixel-level polyp segmentation pipeline on the **Kvasir-SEG** dataset (1,000 colonoscopy images) and focuses not just on accuracy, but on **where and why the model fails**:

1. **Segmentation Model:** U-Net with a pretrained ResNet34 encoder.
2. **Size-Stratified Evaluation:** Compares Dice/IoU across small, medium, and large polyps.
3. **Robustness Testing:** Measures degradation under Gaussian noise and Gaussian blur.
4. **Failure Gallery:** Visualizes the worst-case predictions alongside ground truth.
5. **Interactive Demo:** A clean Streamlit UI for real-time inference.

---

## 📊 Results (Test Set, n = 150)

### Overall Performance
| Metric | Mean | Std |
| :--- | :---: | :---: |
| **Dice Score** | **0.8559** | ± 0.1791 |
| **IoU** | **0.7795** | ± 0.2049 |

*Best Validation Dice during training: `0.8632`*

### Performance by Polyp Size
| Target Size | Dice (Mean ± Std) | IoU (Mean ± Std) | Count |
| :--- | :---: | :---: | :---: |
| **Small** | 0.8446 ± 0.2148 | 0.7710 ± 0.2234 | 50 |
| **Medium** | 0.8711 ± 0.1546 | 0.7977 ± 0.1955 | 50 |
| **Large** | 0.8521 ± 0.1647 | 0.7697 ± 0.1976 | 50 |

**Key Finding:** Performance is relatively flat across size bins, but **standard deviation is high (~0.15–0.21)** across all groups. The model's main weakness is not systematic small-target collapse, but **high per-image variance** — a subset of difficult images fail regardless of size.

### Robustness Under Image Perturbations
| Condition | Dice | Drop vs. Clean |
| :--- | :---: | :---: |
| **Clean** | 0.8559 | — |
| **Gaussian Noise (σ = 0.1)** | 0.6150 | **−0.2410** |
| **Gaussian Blur (5×5)** | 0.8434 | −0.0125 |

**Key Finding:** The model is **highly brittle to additive pixel noise** while remaining largely invariant to blur. This indicates over-reliance on high-frequency pixel-level cues rather than global shape context.

---

## 🖼️ Failure Analysis

The worst 8 test predictions (Input / Ground Truth / Prediction):

![Failure Gallery](failure_gallery.png)

Most failures exhibit **under-segmentation** — the model confidently captures the core of the polyp but misses flat, low-contrast, or irregular boundaries.

---

## 🛠️ Tech Stack

- **Framework:** PyTorch
- **Model:** `segmentation-models-pytorch` (`Unet` + `resnet34` ImageNet encoder)
- **Augmentation:** Albumentations (flips, rotations, shift-scale-rotate, brightness/contrast, noise, blur)
- **Loss:** Dice + BCE (50/50 weighted)
- **UI:** Streamlit + Pillow
- **Data Handling:** OpenCV, NumPy, Pandas

---

## 📂 Project Structure

```text
haa/
├── kvasir-seg/
│   ├── images/                 # 1000 colonoscopy JPGs
│   └── masks/                  # 1000 corresponding ground-truth masks
├── make_split.py               # Generates 70/15/15 split.txt
├── dataset.py                  # PyTorch Dataset + Albumentations
├── train.py                    # Training loop + checkpointing
├── evaluate.py                 # Overall + size-stratified metrics
├── robustness.py               # Noise & blur stress tests
├── gallery.py                  # Generates failure_gallery.png
├── app.py                      # Streamlit UI
├── best_unet_resnet34.pth      # Trained model weights
├── test_results.csv            # Per-image test metrics
└── failure_gallery.png         # Visual failure cases
