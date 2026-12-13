# Impact of Underwater Image Degradations on Image Classification

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Project Overview

This repository presents an applied Computer Vision research project evaluating the robustness of a deep image classifier (**ResNet18**) when exposed to realistic underwater optical and sensor degradations at test time.

Using the **Fish4Knowledge** benchmark dataset, we train a baseline classifier on clean underwater images and systematically measure how classification accuracy and per-class recall degrade across **4 physical distortion types** and **5 severity levels** (20 experimental configurations in total).

---

## Scientific Motivation & Research Question

Underwater vision systems (such as autonomous underwater vehicles and marine biodiversity monitoring cameras) operate in challenging optical environments. Water absorbs light selectively by wavelength, suspended particles scatter light and reduce contrast, and low illumination increases camera sensor noise.

Standard Convolutional Neural Networks (CNNs) often achieve near-perfect accuracy on clean benchmark splits, yet fail silently when test-time image statistics shift (*covariate shift*).

**Research Question:**
> *To what extent do different underwater image degradations (color attenuation, haze, Gaussian blur, and sensor noise) affect the classification robustness of a fine-tuned ResNet18 model?*

---

## Dataset & Anti-Leakage Protocol

We use the five most represented species (`fish_01` to `fish_05`) from the **Fish4Knowledge** dataset (24,971 valid RGB images in total). To remove class imbalance bias, we randomly sample **300 images per class** (`seed=42`), resulting in a balanced dataset of **1,500 images** resized to $224 \times 224$ pixels.

| Class ID | Total Raw Images | Unique Video Tracks | Mean Native Size ($W \times H$) | Selected Balanced | Train / Val / Test |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `fish_01` | 12,112 | 4,240 | $106.6 \times 98.8$ px | 300 | 210 / 45 / 45 |
| `fish_02` | 2,683 | 1,225 | $94.9 \times 86.8$ px | 300 | 210 / 45 / 45 |
| `fish_03` | 3,593 | 1,175 | $100.7 \times 92.5$ px | 300 | 210 / 45 / 45 |
| `fish_04` | 4,049 | 1,021 | $104.6 \times 95.4$ px | 300 | 210 / 45 / 45 |
| `fish_05` | 2,534 | 536 | $93.9 \times 96.2$ px | 300 | 210 / 45 / 45 |
| **Total** | **24,971** | **8,197** | — | **1,500** | **1,050 / 225 / 225** |

**Preventing Temporal Data Leakage:** Fish4Knowledge crops are extracted from continuous tracking trajectories (`track_id`). In our 1,500-image subset, 196 `track_id` groups contain multiple frames. We use `StratifiedGroupKFold` grouped by `track_id` so that **zero tracking sequences overlap** between Train, Validation, and Test sets.

<p align="center">
  <img src="results/figures/01_raw_samples_grid.png" alt="Raw Fish4Knowledge Samples" width="85%">
</p>

---

## Methodology

### 1. ResNet18 Baseline Architecture & Training
- **Backbone:** Pre-trained `ResNet18` (`IMAGENET1K_V1`), replacing the final fully connected layer (`Linear(512 -> 1000)`) with `Linear(512 -> 5)`.
- **Optimization:** Full fine-tuning with `AdamW` ($\text{lr} = 10^{-4}$, $\text{weight\_decay} = 10^{-4}$), `CrossEntropyLoss`, `ReduceLROnPlateau`, batch size $32$, for $20$ epochs.
- **Data Augmentation:** Random horizontal flip ($p = 0.5$) on training images only. No photometric augmentation is applied so that natural color sensitivity can be measured cleanly at test time.
- **Baseline Performance:** The best checkpoint (Epoch 4, $100.00\%$ validation accuracy) achieves **$99.11\%$ test accuracy** ($223/225$) and **$99.11\%$ Macro F1-score** on clean test images.

<p align="center">
  <img src="results/figures/04_baseline_confusion_matrix.png" alt="Baseline Confusion Matrix" width="48%">
</p>

### 2. Underwater Degradation Models (Test-Time Only)
All distortions are applied strictly at test time in linear RGB space $[0, 1]$ before ImageNet normalization, without retraining the classifier:

1. **Color Attenuation (Beer–Lambert selective absorption):**
   $$I' = I \cdot \exp(-\beta \cdot d), \quad \beta = (0.6, 0.2, 0.05), \quad d \in \{1, 2, 4, 6, 8\}$$
2. **Haze (Underwater scattering / Koschmieder–Jaffe–McGlamery model):**
   $$I' = I \cdot t + B \cdot (1 - t), \quad t = \exp(-0.3 \cdot d), \quad B = (0.1, 0.5, 0.6), \quad d \in \{1, 2, 4, 6, 8\}$$
3. **Gaussian Blur (Forward scattering / defocus):**
   $$I' = \text{GaussianBlur}(I, \sigma), \quad \sigma \in \{1, 2, 3, 4, 5\}$$
4. **Additive White Gaussian Noise (Low-light sensor gain noise):**
   $$I' = \text{clip}\big(I + \mathcal{N}(0, \sigma^2),\, 0,\, 1\big), \quad \sigma \in \{0.02, 0.05, 0.10, 0.15, 0.20\}$$

<p align="center">
  <img src="results/figures/06_degradations_examples.png" alt="Underwater Degradations Visual Grid" width="90%">
</p>

---

## Experimental Results

### Summary Across All 20 Configurations (Baseline = 99.11%)

| Degradation | Level 1 | Level 2 | Level 3 | Level 4 | Level 5 | Max Drop ($\Delta_{\text{abs}}$ / $\Delta_{\text{rel}}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gaussian Blur** ($\sigma$) | **99.11%** ($\sigma=1$) | **98.67%** ($\sigma=2$) | **98.67%** ($\sigma=3$) | **98.67%** ($\sigma=4$) | **96.89%** ($\sigma=5$) | $-2.22\text{ pp}$ ($-2.24\%$) |
| **Haze** ($d$) | **99.56%** ($d=1$) | **99.56%** ($d=2$) | **89.33%** ($d=4$) | **50.67%** ($d=6$) | **36.00%** ($d=8$) | $-63.11\text{ pp}$ ($-63.68\%$) |
| **Color Attenuation** ($d$) | **99.11%** ($d=1$) | **90.22%** ($d=2$) | **53.78%** ($d=4$) | **36.00%** ($d=6$) | **35.11%** ($d=8$) | $-64.00\text{ pp}$ ($-64.57\%$) |
| **Gaussian Noise** ($\sigma$) | **88.00%** ($\sigma=0.02$) | **57.78%** ($\sigma=0.05$) | **31.11%** ($\sigma=0.10$) | **21.78%** ($\sigma=0.15$) | **20.44%** ($\sigma=0.20$) | $-78.67\text{ pp}$ ($-79.37\%$) |

<p align="center">
  <img src="results/figures/06_robustness_curves.png" alt="Robustness Curves" width="90%">
</p>

<p align="center">
  <img src="results/figures/06_confusion_matrices_severe.png" alt="Severe Confusion Matrices" width="95%">
</p>

---

## Repository Structure

```text
underwater-image-robustness/
├── configs/
│   └── config.yaml                  # Centralized hyperparameters and degradation grids
├── data/
│   └── README.md                    # Instructions to download and prepare Fish4Knowledge
├── models/                          # Saved model checkpoints (gitignored)
├── results/
│   ├── figures/                     # High-resolution plots (300 DPI)
│   └── tables/                      # CSV experimental tables
├── src/
│   ├── data/
│   │   ├── explore_and_sample.py    # Archive extraction, integrity audit, balanced sampling
│   │   ├── split_dataset.py         # Anti-leakage StratifiedGroupKFold split
│   │   └── dataset.py               # PyTorch Dataset with [0,1] degradation hook
│   ├── degradations/
│   │   └── underwater.py            # Physical underwater degradation models
│   ├── models/
│   │   └── train_baseline.py        # Reproducible ResNet18 fine-tuning pipeline
│   └── evaluation/
│       ├── evaluate_baseline.py     # Clean test evaluation & confusion matrix
│       └── evaluate_degradations.py # 20-configuration robustness benchmark
├── tests/
│   └── test_degradations.py         # Unit tests verifying formulas, shapes, and bounds
├── LICENSE
├── README.md
└── requirements.txt
```

# Dataset Instructions (Fish4Knowledge)

Due to file size and redistribution terms, raw images are excluded from version control.

## 1. Download Official Archives
Download the five most represented species archives (`fish_01.tar` to `fish_05.tar`) from the **Fish4Knowledge** recognition benchmark (do **not** download the segmentation masks):
- `fish_01.tar` (*Dascyllus reticulatus* — 12,112 images)
- `fish_02.tar` (*Plectroglyphidodon dickii* — 2,683 images)
- `fish_03.tar` (*Chromis chrysura* — 3,593 images)
- `fish_04.tar` (*Amphiprion clarkii* — 4,049 images)
- `fish_05.tar` (*Chaetodon lunulatus* — 2,534 images)

Place the five `.tar` archives inside `data/raw/`.

## 2. Extract and Create Balanced Dataset
Run the extraction and stratified sampling script from the repository root:
```bash
python src/data/explore_and_sample.py
python src/data/split_dataset.py
```