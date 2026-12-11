# 🍛 Food Volume Estimation Using Instance Segmentation

Estimate the **volume, weight and calories** of Indian dishes from a **single photo**, with no depth camera or special hardware.

B.Tech project at **SRM University-AP** (Dec 2025), supervised by **Dr. Ravi Kant Kumar**.

![Python](https://img.shields.io/badge/python-3.x-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-InceptionV3-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-MobileSAM%20%7C%20MiDaS-red)
![License](https://img.shields.io/badge/license-MIT-green)

## Overview

Portion size is the hardest part of dietary logging. This project turns one RGB image into a nutrition estimate by combining deep learning with simple, interpretable geometry:

- **InceptionV3** classifies the dish (20 Indian food classes) and the label selects a **shape prior** (disc, cylinder, dome, cone).
- **Mobile-SAM** segments the food zero-shot, then depth-guided and morphological cleanup refines the mask.
- **MiDaS** provides relative monocular depth.
- **Hough plate detection** converts pixels to cm, with per-dish size priors as fallback.
- **Density and energy tables** convert volume to weight and calories.

```
Image → Classifier → Mobile-SAM mask → MiDaS depth → Scale calibration
      → Pseudo-3D shape → Volume → Weight (×density) → Calories (×kcal/g)
```

<!-- ![Architecture](assets/architecture.png) -->

## Results

Validated on 5 real dishes weighed on a digital kitchen scale:

| Food | Actual (g) | Predicted (g) | Error |
|---|---:|---:|---:|
| Chapati | 39.00 | 42.90 | 10.00% |
| Idli | 48.00 | 43.26 | 9.88% |
| Pizza slice | 190.00 | 199.44 | 4.97% |
| Burger | 242.00 | 246.95 | 2.05% |
| Masala dosa | 108.00 | 102.61 | 4.99% |

**Mean error ≈ 6.4%.** Classifier accuracy: **TODO: your final test accuracy**.

> The test set is small (5 samples, fixed camera height and angle). Treat this as a proof of concept.

<!-- ![Sample output](assets/sample_outputs/idli.png) -->

## Repository structure

```
notebooks/
  01_classification.ipynb                 # InceptionV3 transfer learning
  02_segmentation.ipynb                   # Mobile-SAM mask extraction and refinement
  03_volume_estimation_pipeline.ipynb     # end-to-end: depth, calibration, 3D, volume, weight, calories
  archive/                                # earlier experiments (final1-4, SegNeXt, demo, dataset conversion)
scripts/                                  # standalone scripts (TODO: describe test.py and uecfood_volume_estimator.py)
sample_images/                            # a few images to try the pipeline
assets/                                   # figures
models/README.md                          # weight download links
data/README.md                            # dataset instructions
```

## Setup

```bash
git clone https://github.com/<your-username>/food-volume-estimation.git
cd food-volume-estimation
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install git+https://github.com/ChaoningZhang/MobileSAM.git
jupyter notebook
```

1. Download the weights listed in [`models/README.md`](models/README.md) into `models/`.
2. (Only for training) download the dataset as described in [`data/README.md`](data/README.md).

Tested on macOS (Apple Silicon, M2) with Python <version>. CPU works; a GPU or Apple Silicon speeds up SAM and MiDaS.

## How to run

| Goal | Notebook |
|---|---|
| Train / evaluate the classifier | `notebooks/01_classification.ipynb` |
| See segmentation and mask refinement | `notebooks/02_segmentation.ipynb` |
| Estimate volume, weight and calories for an image | `notebooks/03_volume_estimation_pipeline.ipynb` (set the image path in the first cells; try `sample_images/`) |

Example output:

```
Food: idli
Confidence: 0.8525
Volume (cm³): 67.2100
Weight (g): 43.2583
Calories (kcal): 74.6425
```

## Dataset

Indian Food Images dataset (Kaggle, 20 classes), cleaned (corrupt, empty and off-class images removed) and resized to 299×299, split as `data/train/<class>/` and `data/test/<class>/`. Classes: burger, butter_naan, chai, chapati, chole_bhature, dal_makhani, dhokla, fried_rice, idli, jalebi, kaathi_rolls, kadai_paneer, kulfi, masala_dosa, momos, paani_puri, pakode, pav_bhaji, pizza, samosa.

## Method summary

| Stage | Method |
|---|---|
| Classification | InceptionV3 (ImageNet), frozen-backbone training then selective fine-tuning; dropout, L2, augmentation; EarlyStopping / ReduceLROnPlateau / ModelCheckpoint |
| Segmentation | Mobile-SAM automatic masks, depth-guided correction, morphological open/close |
| Depth | MiDaS DPT-Hybrid (relative depth), normalised and smoothed |
| Scale | Hough circle plate detection (~27 cm plate), fallback dish-size priors |
| Geometry | Disc/cylinder πr²h, dome (spherical cap), cone ⅓πr²h |
| Nutrition | weight = density × volume; calories = kcal/g × weight (tables from FAO/WHO and ICMR-NIN, tuned on real samples) |

## Limitations

- Monocular depth is relative, so scale depends on plate detection or size priors.
- Lookup tables were tuned on a handful of real samples.
- Sensitive to camera angle and height (top-down works best).
- Single isolated dishes only; mixed plates are unsupported.
- Thin items like chapati are overestimated.

## Future work

Multi-food and mixed meals, multi-view or LiDAR depth, automatic plate/utensil calibration, Mobile-SAM fine-tuning on Indian cuisine, and on-device deployment (CoreML / TensorRT).

## Authors

- **Sreemayi Billa**: <GitHub link>
- **Chiratanagalla Venkata Joshith**: <GitHub link>

Supervisor: Dr. Ravi Kant Kumar, Dept. of CSE, SRM University-AP.

## Acknowledgements

InceptionV3 (Szegedy et al.), [Mobile-SAM](https://github.com/ChaoningZhang/MobileSAM), [MiDaS](https://github.com/isl-org/MiDaS), and the Indian Food Images dataset by Sourav Banerjee (Kaggle).

## License

MIT, see [LICENSE](LICENSE). The dataset and third-party weights keep their own licenses.
