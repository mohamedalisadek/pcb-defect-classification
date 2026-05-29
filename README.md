# PCB Defect Classification — CIE-552 Computer Vision

**Zewail City of Science and Technology**
Communications and Information Engineering · Spring 2025

**Authors:** Mohamed Ali Sadek · Abdalrahman Magdy · Ahmed Amgad

---

## Overview

This repository presents a controlled, three-way comparative study of classical and deep learning pipelines for nine-class PCB defect classification on the DsPCBSD+ dataset. The system operates on pre-localized defect crops, following the two-stage Automated Optical Inspection (AOI) convention in which a dedicated hardware stage provides localization and a software classifier determines defect type.

All three models train on an identical offline-augmented dataset under the same class-weighting strategy, ensuring that measured performance gaps are attributable solely to architectural differences rather than data exposure or preprocessing variation.

---

## Results Summary

| Model | Accuracy | Macro F1 |
|---|---|---|
| Classical HOG + XGBoost | 79.49% | 76.43% |
| Custom Residual CNN (scratch) | 92.94% | 92.29% |
| EfficientNet-B0 (full fine-tune) | **95.82%** | **95.12%** |

All nine defect classes exceed 87% F1 under the EfficientNet-B0 pipeline. The persistent SC → SP confusion (7%) across both deep learning models represents the primary open problem.

---

## Repository Structure

```
.
├── 00_Dataset_EDA_Augmentation.ipynb   # Data pipeline, deduplication, EDA, offline augmentation
├── Exp1_Classical_pipeline.ipynb       # HOG + LBP feature extraction and XGBoost classifier
├── Exp2_Custom_CNN.ipynb               # Custom residual CNN trained from scratch
├── Exp3_Transfer_Learning.ipynb        # EfficientNet-B0 full fine-tune
├── PCB_Defect_Classification_Report_Paper.pdf  # Full technical report
├── manifest.json                       # Dataset split paths and class metadata (generated)
├── class_weights.json                  # Square-root inverse-frequency class weights (generated)
└── pcb_dataset/                        # Offline-augmented image dataset (generated)
    ├── train/
    │   ├── 0_SH/
    │   ├── 1_SP/
    │   └── ...
    ├── val/
    └── test/
```

> `manifest.json`, `class_weights.json`, and `pcb_dataset/` are produced by running `00_Dataset_EDA_Augmentation.ipynb` and are not committed to version control due to size. All downstream notebooks load from `manifest.json` — do not modify split paths manually.

---

## Dataset

**DsPCBSD+** — 10,259 real PCB images at 226×226 px, captured from Guangzhou FastPrint Technology production lines, annotated with YOLO-format bounding boxes across nine defect classes.

| ID | Code | Class Name | Train Annotations |
|---|---|---|---|
| 0 | SH | Short | 745 |
| 1 | SP | Spur | 3,655 |
| 2 | SC | Spurious Copper | 1,307 |
| 3 | OP | Open | 1,431 |
| 4 | MB | Mouse Bite | 1,983 |
| 5 | HB | Hole Breakout | 2,275 |
| 6 | CS | Conductor Scratch | 2,042 |
| 7 | CFO | Conductor Foreign Object | 1,409 |
| 8 | BMFO | Board Material Foreign Object | 1,327 |
| | | **Total** | **16,174** |
| | | Max/min imbalance | 4.9:1 |

**Splits** (after deduplication via dHash perceptual hashing):

- Train: 8,199 images
- Val: 1,024 images (used for checkpoint selection)
- Test: 1,025 images (held out; used only for final evaluation)

11 near-duplicate images were removed (9 within-train, 2 cross-split exact duplicates) to prevent data leakage.

---

## Data Pipeline

### Deduplication

Perceptual hashing (dHash, Hamming distance threshold 4) identifies and removes near-duplicate images before splitting, using the same algorithm published by the DsPCBSD+ authors.

### Class Imbalance — Square-Root Weighting

Plain inverse-frequency weighting (5:1 penalty ratio) was found to overcorrect the dominant class (SP recall dropped to 0.67 in preliminary runs). The adopted square-root formula reduces the effective penalty ratio to approximately 2.2:1:

```
w_i = sqrt(c_max / c_i) / max_j( sqrt(c_max / c_j) )
```

This yields SH weight 1.000 and SP weight 0.451. Weights are saved to `class_weights.json` and loaded identically by all pipelines.

### Offline Augmentation

Six deterministic transforms are applied to every training crop and saved to disk before any training begins:

1. Original
2. Horizontal flip
3. Vertical flip
4. 90-degree clockwise rotation
5. Brightness +30%
6. Gaussian noise (sigma = 15)

The 16,174 training crops expand to 97,026 augmented images. Augmentation is performed offline — not online — so that HOG features in the classical pipeline and CNN training see identical data, making the architectural choice the sole experimental variable.

---

## Experiment 1 — Classical Pipeline

**Notebook:** `Exp1_Classical_pipeline.ipynb`

### Feature Extraction (2,099 dims total)

| Descriptor | Dims | What it captures |
|---|---|---|
| HOG Fine (8-px cells) | 1,764 | Local gradient direction at fine scale |
| HOG Coarse (16-px cells) | 324 | Broader gradient structure |
| LBP R=1, P=8 | 11 | Local micro-texture |
| LBP R=2, P=16 | 18 | Texture at defect-object scale |
| Hu Moments | 7 | Rotation-invariant global shape |
| Gradient Magnitude Stats | 3 | Mean, std, max edge strength |

### Classifier

XGBoost with 500 trees, max depth 6, learning rate 0.05, subsample 0.8. Sample weights from `class_weights.json` scale the gradient contribution of each training sample.

---

## Experiment 2 — Custom Residual CNN

**Notebook:** `Exp2_Custom_CNN.ipynb`

### Architecture

Four-block VGG-style CNN with residual shortcuts. Each ConvBlock applies two 3×3 convolutions with BatchNorm and ReLU, adds the input via a 1×1 projection shortcut (when channel dimensions change), and applies 2×2 max pooling.

```
Input (224×224×3)
  -> ConvBlock  3 -> 32   (112×112)
  -> ConvBlock 32 -> 64   ( 56×56)
  -> ConvBlock 64 -> 128  ( 28×28)
  -> ConvBlock 128 -> 256 ( 14×14)
  -> Global Average Pooling -> 256-dim
  -> FC 256, Dropout(0.4)
  -> FC 128, Dropout(0.3)
  -> FC 9 (logits)
```

Total trainable parameters: 1,316,169

### Training Protocol

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 5e-4 |
| Weight decay | 1e-4 |
| LR schedule | Cosine Annealing to 5e-6 over 50 epochs |
| Label smoothing | 0.1 |
| Loss | Weighted CrossEntropy |
| Sampler | WeightedRandomSampler, N/2 = 48,513 per epoch |
| Early stopping patience | 10 epochs |

Best checkpoint: epoch 28 (val acc 93.43%).

---

## Experiment 3 — Transfer Learning (EfficientNet-B0)

**Notebook:** `Exp3_Transfer_Learning.ipynb`

### Model Selection

EfficientNet-B0 (4.3M parameters) was selected over alternatives (ConvNeXt-Tiny, 28M) for its compound-scaled accuracy-efficiency frontier. A frozen-backbone configuration (Condition A) reached only 80.5% val accuracy at early stopping, confirming that full fine-tuning (Condition B) is required given the domain gap between ImageNet and PCB imagery.

### Architecture

The original 1000-class head is replaced with:

```
... EfficientNet-B0 backbone (pretrained, ImageNet) ...
  -> Head Conv + Global Average Pooling -> 1280-dim
  -> Dropout(0.3)
  -> FC 1280 -> 256, ReLU
  -> Dropout(0.2)
  -> FC 256 -> 9 (logits)
```

### Training Protocol

Mirrors Experiment 2 with two additions:

- Mixed-precision training (`torch.amp.autocast` + `GradScaler`) for 1.5–2× speedup on T4 GPU.
- `torch.compile()` (PyTorch >= 2.0) for a further ~20% kernel-fusion speedup.
- 30 epochs max (reduced from 50; early stopping expected to terminate earlier).

Best checkpoint: epoch 25 (val acc 95.87%).

---

## Per-Class F1 Results

| Class | Classical | Custom CNN | EfficientNet-B0 | Delta (1->3) |
|---|---|---|---|---|
| SH — Short | 0.77 | 0.93 | 0.95 | +0.18 |
| SP — Spur | 0.86 | 0.94 | 0.97 | +0.11 |
| SC — Spurious Copper | 0.69 | 0.85 | 0.87 | +0.18 |
| OP — Open | 0.85 | 0.93 | 0.97 | +0.12 |
| MB — Mouse Bite | 0.78 | 0.88 | 0.95 | +0.17 |
| HB — Hole Breakout | 0.99 | 0.99 | 1.00 | +0.01 |
| CS — Conductor Scratch | 0.75 | 0.96 | 0.98 | +0.23 |
| CFO — Conductor FO | 0.56 | 0.87 | 0.93 | +0.37 |
| BMFO — Board Material FO | 0.63 | 0.93 | 0.95 | +0.32 |
| **Macro** | **0.76** | **0.92** | **0.95** | **+0.19** |

The largest classical failures (CFO, BMFO) arise from visual heterogeneity of foreign object classes: HOG encodes which gradient directions are present, not why they are present. The CNN learns a representation of "material that does not belong here," generalizing across the visual diversity of foreign object instances.

---

## Reproduction

### Prerequisites

```bash
pip install torch torchvision efficientnet-pytorch xgboost scikit-learn opencv-python numpy pandas matplotlib seaborn imagehash
```

All experiments were run on a Kaggle T4 GPU (16 GB VRAM). `SEED = 42` is fixed across PyTorch, NumPy, and Python's `random` module throughout.

### Execution Order

```
1. 00_Dataset_EDA_Augmentation.ipynb   # Must run first — generates manifest.json,
                                        # class_weights.json, and pcb_dataset/
2. Exp1_Classical_pipeline.ipynb
3. Exp2_Custom_CNN.ipynb
4. Exp3_Transfer_Learning.ipynb
```

All downstream notebooks read `manifest.json` for split paths and `class_weights.json` for loss weights. Do not re-run the data notebook after experiments have started, as it will regenerate the manifest and may alter the random split.

---

## Limitations

- **Localization oracle required.** The classification formulation assumes ground-truth bounding boxes are available at inference. A production system must integrate an upstream detector.
- **Evaluation scope.** The test set is drawn from the official DsPCBSD+ validation split; truly withheld production data may yield different figures.
- **Deployment footprint.** EfficientNet-B0 at 4.3M parameters requires quantization or knowledge distillation for real-time embedded AOI deployment.
- **Residual SC → SP confusion (7%).** Visual ambiguity between spurious copper and legitimate spur structures persists across both deep learning models. Multi-scale input or dedicated fine-grained losses (e.g., ArcFace) are identified as the primary candidates for closing this gap.

---

## Citation

If you reference this work, please cite the DsPCBSD+ dataset:

> H. Su et al., "DsPCBSD+: A Large-Scale PCB Surface Defect Dataset," *Scientific Data*, 2023.

---

## License

This repository is released for academic and educational use within the scope of CIE-552 at Zewail City of Science and Technology. The DsPCBSD+ dataset is subject to its own license terms as published by the original authors.
