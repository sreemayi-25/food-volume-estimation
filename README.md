# 🍛 Food Volume Estimation Using Instance Segmentation

Estimate the **volume, weight and calories** of Indian dishes from a **single photo**, with no depth camera, scale or special hardware.

Built as a B.Tech project at **SRM University-AP** (Dec 2025) under **Dr. Ravi Kant Kumar**.

![Python](https://img.shields.io/badge/python-3.10+-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-InceptionV3-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-MobileSAM%20%7C%20MiDaS-red)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Table of contents
- [Overview](#overview)
- [How it works](#how-it-works)
- [Results](#results)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Dataset](#dataset)
- [Usage](#usage)
- [Method details](#method-details)
- [Limitations](#limitations)
- [Future work](#future-work)
- [Authors](#authors)
- [Acknowledgements](#acknowledgements)
- [License](#license)

## Overview

Tracking portion size is the hardest part of dietary logging. Weighing scales are inconvenient and self-reported portions are unreliable. This project turns one RGB image into a nutrition estimate by combining deep learning with simple, interpretable geometry.

**Key ideas**
- **Classification as a shape prior:** the predicted dish selects a geometric model (disc, cylinder, dome or cone) plus its typical height, density and energy density.
- **Zero-shot segmentation:** Mobile-SAM isolates the food with no annotation or training.
- **Monocular depth:** MiDaS provides relative height cues.
- **Scale calibration:** Hough-based plate detection converts pixels to centimetres, with per-dish size priors as a fallback.
- **Modular design:** each stage can be swapped or upgraded independently.

## How it works

```
Input RGB image
   │
   ├─► InceptionV3 classifier (20 Indian food classes) ──► label + confidence
   ├─► Mobile-SAM segmentation + depth-guided cleanup ───► food mask
   ├─► MiDaS (DPT-Hybrid) monocular depth ───────────────► relative height map
   ├─► Scale calibration (plate Hough circle / size priors) ► pixels → cm
   ├─► Pseudo-3D reconstruction (disc / cylinder / dome / cone) ► volume (cm³)
   ├─► Density table ─────────────────────────────────────► weight (g)
   └─► Energy table ──────────────────────────────────────► calories (kcal)
```

`weight = density × volume`  ·  `calories = kcal_per_gram × weight`

<!-- Add figures: -->
<!-- ![Architecture](assets/architecture.png) -->
<!-- ![Sample output](assets/sample_output.png) -->

## Results

Validated on **5 real dishes** photographed under controlled conditions and weighed on a digital kitchen scale:

| Food | Actual (g) | Predicted (g) | Abs. error (g) | Error |
|---|---:|---:|---:|---:|
| Chapati | 39.00 | 42.90 | 3.90 | 10.00% |
| Idli | 48.00 | 43.26 | 4.74 | 9.88% |
| Pizza slice | 190.00 | 199.44 | 9.44 | 4.97% |
| Burger | 242.00 | 246.95 | 4.95 | 2.05% |
| Masala dosa | 108.00 | 102.61 | 5.39 | 4.99% |

**Mean error ≈ 6.4%.** Well-defined volumes (burger, pizza) work best. Very thin items like chapati are overestimated because thickness is hard to recover from monocular depth.

**Classifier accuracy:** TODO: add your final test accuracy here.

> ⚠️ The validation set is small (5 samples, fixed camera height and angle). Treat these numbers as a proof of concept, not a general accuracy claim.

## Repository structure

```
.
├── notebooks/          # original experiments
│   ├── classification_Model.ipynb
│   ├── segmentation.ipynb
│   └── final5.ipynb    # end-to-end pipeline
├── src/fve/            # reusable package
│   ├── config.py       # heights, densities, kcal/g, shape priors
│   ├── classifier.py
│   ├── segmentation.py
│   ├── depth.py
│   ├── calibration.py
│   ├── geometry.py
│   ├── nutrition.py
│   └── pipeline.py
├── scripts/
│   ├── train_classifier.py
│   └── run_inference.py
├── data/               # dataset (not tracked)
├── models/             # weights (not tracked)
├── assets/             # figures
├── docs/Project_Report.pdf
└── tests/
```

## Installation

```bash
git clone https://github.com/<your-username>/food-volume-estimation.git
cd food-volume-estimation
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install git+https://github.com/ChaoningZhang/MobileSAM.git
```

**Model weights** (see `models/README.md`):
- `models/inceptionv3_food.keras`: trained classifier. Download link: `<add link>`
- `models/mobile_sam.pt`: official Mobile-SAM checkpoint
- MiDaS downloads automatically through `torch.hub` on first run

A GPU or Apple Silicon is optional. CPU works but is slower for SAM and MiDaS.

## Dataset

Uses the **Indian Food Images** dataset from Kaggle (20 classes). Arrange it as:

```
data/
├── train/<class_name>/*.jpg
└── test/<class_name>/*.jpg
```

Classes: burger, butter_naan, chai, chapati, chole_bhature, dal_makhani, dhokla, fried_rice, idli, jalebi, kaathi_rolls, kadai_paneer, kulfi, masala_dosa, momos, paani_puri, pakode, pav_bhaji, pizza, samosa.

Cleaning applied: removal of corrupt, empty and off-class images (ads, packaged food, multi-dish photos), resizing to 299×299.

## Usage

**Train the classifier** (frozen backbone, then selective fine-tuning):
```bash
python scripts/train_classifier.py --data_dir data --epochs_head 15 --epochs_finetune 25
```

**Run on an image:**
```bash
python scripts/run_inference.py --image path/to/food.jpg --visualize
```

Sample output:
```
==========================
Food: idli
Confidence: 0.8525
Volume (cm3): 67.2100
Weight (g): 43.2583
Calories (kcal): 74.6425
==========================
```

**Notebooks:** open `notebooks/final5.ipynb` for the full step-by-step pipeline with visualisations.

## Method details

**Classification.** InceptionV3 (ImageNet pretrained) with transfer learning: first train the head with a frozen backbone, then unfreeze the top blocks at a lower learning rate. Regularisation: dropout, L2 weight decay and augmentation. Callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint.

**Segmentation.** Mobile-SAM automatic mask generation, with the best candidate selected and then refined by depth-guided correction and morphological opening/closing.

**Depth and scale.** MiDaS gives relative depth only. Absolute scale comes from a detected plate (assumed ~27 cm) or from known dish sizes (idli ≈ 6.75 cm, chapati ≈ 17 cm, masala dosa ≈ 31 cm).

**Geometry.** Per-dish shape priors:

| Shape | Dishes | Volume |
|---|---|---|
| Disc / cylinder | chapati, pizza, naan, … | πr²h |
| Dome | idli, burger, momos | spherical cap |
| Cone | masala dosa, samosa, kulfi | ⅓πr²h |

Heights, densities and kcal/g values are in `src/fve/config.py` and were derived from food-composition literature (FAO/WHO, ICMR-NIN Indian Food Composition Tables) and adjusted using real measurements.

## Limitations

- Monocular depth is relative, so absolute scale depends on plate detection or size priors.
- Lookup tables were tuned on a handful of real samples.
- Accuracy depends on camera angle and height (top-down shots work best).
- Single, isolated dishes only. Mixed plates and multi-food scenes are unsupported.
- Segmentation can leak onto the plate or miss regions under shadows and glossy surfaces.

## Future work

- Multi-food detection and mixed meals
- Multi-view or LiDAR-assisted depth, and a ground-truth 3D dataset
- Automatic plate and utensil calibration
- Fine-tuning Mobile-SAM on Indian cuisine
- On-device deployment (CoreML, TensorRT) and a mobile app

## Authors

- **Sreemayi Billa**: <GitHub link>
- **Chiratanagalla Venkata Joshith**: <GitHub link>

Supervised by **Dr. Ravi Kant Kumar**, Department of CSE, SRM University-AP.

## Acknowledgements

- [InceptionV3](https://arxiv.org/abs/1512.00567), Szegedy et al.
- [Mobile-SAM](https://github.com/ChaoningZhang/MobileSAM)
- [MiDaS](https://github.com/isl-org/MiDaS), Ranftl et al.
- Indian Food Images dataset, Sourav Banerjee (Kaggle)

## License

MIT. See [LICENSE](LICENSE). The dataset and third-party model weights keep their own licenses.
