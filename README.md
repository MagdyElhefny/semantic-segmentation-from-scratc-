# Semantic Segmentation on CamVid — UNet vs. DeepLabV3+

A from-scratch implementation and comparison of two semantic segmentation architectures — **UNet (with a ResNet50 encoder)** and **DeepLabV3+ (with a Xception encoder and ASPP module)** — trained and evaluated on the **CamVid** dataset.

<p align="center">
  <img src="U-net\visualizations\combined_images.png"  alt="Sample predictions: input image, ground truth mask, and model prediction  For U-net model" width="100%">
</p>
<p align="center">
  <img src="DeepLabv3+\Visualization\comparison1.PNG" alt="Sample predictions: input image, ground truth mask, and model prediction For Deeplabv3+ model" width="100%">
</p>

<p align="center">
  <em>Left to right: input frame — ground truth mask — model prediction</em>
</p>

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Class Distribution](#class-distribution)
- [Project Structure](#project-structure)
- [Models](#models)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Visualizations](#visualizations)
- [Key Observations](#key-observations)
- [Future Work](#future-work)
- [References](#references)

---

## Overview

This repository contains two independent semantic segmentation pipelines built from scratch in PyTorch:

| Model | Encoder | Key Component |
|---|---|---|
| **UNet** | ResNet50 | Skip connections + symmetric decoder |
| **DeepLabV3+** | Xception | ASPP (Atrous Spatial Pyramid Pooling) + decoder with feature fusion |

Both models are trained on the same dataset, with comparable training setups, to provide a fair benchmark between a classic encoder-decoder architecture and a modern dilated-convolution-based architecture.

---

## Dataset

This project uses the **[CamVid (Cambridge-driving Labeled Video Database)](https://www.kaggle.com/datasets/carlolepelaars/camvid)** dataset, a collection of road-scene images captured from a moving vehicle, annotated with per-pixel semantic labels (32 classes) for urban driving scenarios — including roads, vehicles, pedestrians, buildings, and more.

- **Source:** [Kaggle — CamVid Dataset](https://www.kaggle.com/datasets/carlolepelaars/camvid)
- **Task:** Pixel-wise semantic segmentation
- **Classes:** 32 (with significant class imbalance — see below)

---

## Class Distribution

The dataset exhibits strong class imbalance, with dominant classes like *Building*, *Road*, and *Sky* making up the majority of pixels, while important but rare classes (*Bicyclist*, *Child*, *Pedestrian*, *SignSymbol*) are severely underrepresented. This imbalance directly impacts per-class IoU and motivated the use of mIoU (rather than pixel accuracy alone) as the primary evaluation metric.

| Class Index | Class Name | Pixel Count | Percentage |
|---|---|---|---|
| 2 | Bicyclist | 119 | 0.02% |
| 4 | Building | 120,463 | 22.98% |
| 5 | Car | 17,738 | 3.38% |
| 7 | Child | 75 | 0.01% |
| 8 | Column_Pole | 6,026 | 1.15% |
| 9 | Fence | 11,310 | 2.16% |
| 10 | LaneMkgsDriv | 9,811 | 1.87% |
| 11 | LaneMkgsNonDriv | 899 | 0.17% |
| 12 | Misc_Text | 1,234 | 0.24% |
| 14 | OtherMoving | 2,009 | 0.38% |
| 15 | ParkingBlock | 3,881 | 0.74% |
| 16 | Pedestrian | 1,942 | 0.37% |
| 17 | Road | 123,989 | 23.65% |
| 18 | RoadShoulder | 4,417 | 0.84% |
| 19 | Sidewalk | 37,681 | 7.19% |
| 20 | SignSymbol | 1,002 | 0.19% |
| 21 | Sky | 85,993 | 16.40% |
| 22 | SUVPickupTruck | 2,531 | 0.48% |
| 24 | TrafficLight | 1,991 | 0.38% |
| 26 | Tree | 44,243 | 8.44% |
| 29 | VegetationMisc | 3,730 | 0.71% |
| 30 | Void | 29,925 | 5.71% |
| 31 | Wall | 13,279 | 2.53% |

> **Note:** The top 3 classes (Road, Building, Sky) account for **~63%** of all labeled pixels, while the bottom 5 classes combined account for less than **1%**.

---

## Project Structure

```
U-net/
│
├── config/
│   └── config.py                  # All configuration settings / hyperparameters
│
├── data/
│   ├── __init__.py
│   ├── dataset.py                 # CamVid Dataset with auto-discovery
│   ├── dataloader.py              # DataLoader builder (+ augmentations)
│   └── utils.py                   # Visualization utilities
│
├── models/
│   ├── __init__.py
│   ├── encoder.py                 # ResNet50 encoder (UNet) / Xception encoder (DeepLabV3+)
│   ├── decoder.py                 # Decoder blocks
│   ├── unet.py                    # Full UNet model
│   ├── deeplabv3plus.py           # Full DeepLabV3+ model
│   └── aspp.py                    # ASPP module (Atrous Spatial Pyramid Pooling)
│
├── utils/
│   ├── __init__.py
│   ├── metrics.py                 # Pixel accuracy, IoU calculations
│   ├── losses.py                  # DiceLoss, CombinedLoss
│   ├── training.py                # Train / validate loops
│   ├── early_stopping.py          # Early stopping
│   └── logger.py                  # Logging utilities
│
├── logs/                          # Training logs (.log, .csv, .json snapshots)
├── checkpoints/                   # Saved model weights (best / last / periodic)
├── metrics/                       # Metrics reports (overall + per-class)
├── visualizations/                # Training curves & prediction visualizations
│
├── train.py                       # Main training script
├── test.py                        # Testing / evaluation script
├── inference.py                   # Single-image inference
├── README.md                      # This file
└── RESULTS.md                     # Detailed results report
```

---

## Models

### 1. UNet (ResNet50 Encoder)
A classic encoder-decoder architecture with skip connections between corresponding encoder and decoder stages, using a ResNet50 backbone as the encoder to leverage stronger pretrained feature extraction.

### 2. DeepLabV3+ (Xception Encoder)
Uses a Xception backbone combined with an **ASPP (Atrous Spatial Pyramid Pooling)** module to capture multi-scale context, followed by a lightweight decoder that fuses low-level and high-level features for sharper boundary predictions.

---

## Results

### Training & Validation (Final Epoch)

| Metric | UNet (Epoch 87) | DeepLabV3+ (Epoch 97) |
|---|---|---|
| **Train Loss** | 0.2657 | 0.2269 |
| **Train Accuracy** | 91.93% | 93.12% |
| **Val Loss** | 0.3647 | 0.4073 |
| **Val Accuracy** | 89.61% | 90.31% |
| **Val mIoU** | 0.4235 | 0.5007 |

### Test Set Performance

| Metric | UNet | DeepLabV3+ |
|---|---|---|
| **Pixel Accuracy** | 87.16% | 87.93% |
| **Mean IoU** | 0.3324 | 0.4327 |

> See [`RESULTS.md`](RESULTS.md) for full per-class IoU breakdowns and training curves.

---

## Installation

```bash
git clone <your-repo-url>
cd semantic_segmentation_camvid
pip install -r requirements.txt
```

Download the dataset from [Kaggle — CamVid](https://www.kaggle.com/datasets/carlolepelaars/camvid) and place it according to the path expected in `config/config.py`.

---

## Usage

**Train a model:**
```bash
python train.py --config config/config.py
```

**Evaluate on the test set:**
```bash
python test.py --checkpoint checkpoints/best_unet_camvid.pth
```

**Run inference on a single image:**
```bash
python inference.py --image path/to/image.png --checkpoint checkpoints/best_unet_camvid.pth
```

---

## Visualizations

Training curves, sample batches, and prediction comparisons (input / ground truth / prediction) are saved automatically to `visualizations/` during training and testing. See the example at the top of this README.

---

## Key Observations

- **DeepLabV3+ outperforms UNet** across nearly all metrics — most notably on **mIoU** (0.4327 vs. 0.3324 on the test set), which better reflects performance on minority classes than pixel accuracy.
- Despite a lower training loss, DeepLabV3+'s **validation loss is higher** than UNet's, even though its validation accuracy and mIoU are both better — worth further investigation (e.g., loss function differences, class weighting, or calibration effects).
- Pixel accuracy alone is a misleading metric for this dataset given the severe class imbalance (Road, Building, and Sky alone make up ~63% of all pixels); **mIoU is the more reliable indicator** of true segmentation quality.

---

## Future Work

- Add class-weighted loss or focal loss to better handle rare classes (Bicyclist, Child, SignSymbol).
- Experiment with stronger augmentation strategies.
- Try additional architectures (e.g., SegFormer, Mask2Former) for further benchmarking.

---

## References

- Dataset: [CamVid on Kaggle](https://www.kaggle.com/datasets/carlolepelaars/camvid)
- Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation* (2015)
- Chen et al., *Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation (DeepLabV3+)* (2018)