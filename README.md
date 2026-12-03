# Multi-Label Classification of Chest X-ray Pathologies on ChestMNIST

Official repository for the paper **"Multi-Label Classification of Chest X-ray Pathologies on ChestMNIST"** by **Andrea Tressoldi** and **Mattia Storgato**.

This project systematically evaluates convolutional architectures of increasing complexity trained **from scratch** on the $128 \times 128$ grayscale **ChestMNIST** benchmark (MedMNIST v2), comparing a sequential CNN baseline, a custom residual backbone, a triple-attention architecture inspired by $\text{A}^3\text{Net}$, and a purely convolutional multi-scale dilated (atrous) network.

---

## Repository Structure

```text
.
├── notebooks/
│   ├── 01_eda_and_baseline.ipynb          # Exploratory Data Analysis & Baseline CNN
│   ├── 02_ablation_study.ipynb            # Training & validation of ResNet, MS-ResNet, and A3Net
│   └── 03_test_evaluation_and_gradcam.ipynb # Final test-set evaluation, bootstrap & Grad-CAM demos
│   └── results224                         # test using the 224x224 pixel dataset
│   └── study-with-224-dataset             # Final test-set evaluation using the 224x224 pixel dataset
├── models/                                # Saved Keras models (.keras)
│   ├── baseline.keras
│   ├── model_resnet.keras
│   ├── ms_resnet.keras
│   └── a3net.keras
├── results/                               # Saved training histories, metrics & complexity logs (.json)
│   ├── *_history.json
│   ├── *_val_results.json
│   ├── *_complexity.json
│   └── preprocessing.json
├── requirements.txt
└── README.md
```

---

## Dataset & Preprocessing

We use the $128 \times 128$ grayscale version of **ChestMNIST** from the [MedMNIST v2](https://medmnist.com/) collection, derived from NIH ChestX-ray14 and comprising **14 binary pathology labels** per image (with all-zero vectors corresponding to *"No Finding"*).

* **Official split:** $78,468$ training, $11,219$ validation, and $22,433$ test images.
* **Standardization:** Pixel intensities are scaled to $[0, 1]$ and standardized using training-set statistics ($\mu = 0.498$, $\sigma = 0.247$).
* **Data Augmentation (training only):** Random rotation ($\pm 10^\circ$), translation ($\pm 8\%$), zoom ($\pm 10\%$), contrast ($\pm 15\%$), and brightness ($\pm 15\%$). Horizontal/vertical flips are deliberately excluded to preserve thoracic anatomical orientation.
* **Class Imbalance:** Training uses a **soft-weighted Binary Cross-Entropy** loss computed on raw logits with per-class weights $\tilde{w}_c = \sqrt{N_c^{-} / N_c^{+}}$.

> **Note:** The dataset file (`chestmnist_128.npz`) is not included in this repository due to file size limits. It can be downloaded via the official `medmnist` Python package or from the MedMNIST v2 release page.

---

## Architectures Evaluated

All models are trained from scratch for up to $50$ epochs (batch size $128$, initial learning rate $\eta = 10^{-3}$, `EarlyStopping` with patience $6$, and `ReduceLROnPlateau` with factor $0.5$ and patience $2$ monitoring validation Macro ROC-AUC):

1. **Baseline CNN (`baseline`):** Four sequential convolutional blocks ($32 \to 64 \to 128 \to 256$ filters, $3 \times 3$ Conv + BN + ReLU + $2 \times 2$ MaxPool), Global Average Pooling (GAP), Dropout ($p = 0.3$), and a 14-unit linear output layer. Optimized with Adam.
2. **ResNet Backbone (`model_resnet`):** $3 \times 3$ stem followed by four residual stages ($32, 64, 128, 256$ channels) using strided $3 \times 3$ convolutions ($s = 2$) for downsampling and $1 \times 1$ projected shortcuts. Optimized with Adam.
3. **Triple-Attention Network (`a3net`):** Regularized residual backbone (`SpatialDropout2D` with $p = 0.05$ and $p = 0.10$ at the $16 \times 16$ and $8 \times 8$ stages; `AdamW` with weight decay $\lambda = 10^{-4}$) equipped with **Channel-wise**, **Element-wise** (with residual formulation $(1 + A) \odot F'$), and **Scale-wise** attention across three feature scales ($32 \times 32$, $16 \times 16$, and $8 \times 8$).
4. **Multi-Scale Dilated ResNet (`ms_resnet`):** Same regularized residual backbone and `AdamW` setup, replacing attention with a **Multi-Scale Dilated (Atrous) Convolutional Block** at the $8 \times 8 \times 256$ stage composed of four parallel branches ($1 \times 1$ Conv and $3 \times 3$ Conv with dilation rates $d \in \{1, 2, 3\}$) fused via a $1 \times 1$ residual projection.

---

## Summary of Results

| Model | Params | FLOPs (M) | Inf. (ms/img) | Val Macro AUC | Test Macro AUC | Test Macro AUPRC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline CNN** | 392,878 | 465,4 | 0,158 | 0,7880 | 0,7857 | 0,1737 |
| **ResNet Backbone** | 1,233,454 | 523,9 | 0,291 | 0,8017 | 0,7991 | 0,1910 |
| **A3Net (Triple Attention)** | 1,384,873 | 567,2 | 0,321 | 0,7988 | 0,8000 | 0,1939 |
| **MS-ResNet (Multi-Scale)** | 1,826,350 | 604,6 | 0,352 | `0,8019` | 0,8014 | 0,1851 |

*(Update the `TBD` entries with your final test-set metrics and complexity values from `results/*_complexity.json` and notebook `03_test_evaluation_and_gradcam.ipynb`.)*

---

## Setup & Reproduction

### 1. Environment Installation

```bash
pip install -r requirements.txt
```

Main dependencies: `tensorflow`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`.

### 2. Running the Notebooks

Execute the notebooks in numerical order (tested on Kaggle GPU T4):
1. `notebooks/01_eda_and_baseline.ipynb` — Exploratory analysis, class distribution, mean pathology heatmaps, and baseline training.
2. `notebooks/02_ablation_study.ipynb` — Training and validation of `model_resnet`, `ms_resnet`, and `a3net`.
3. `notebooks/03_test_evaluation_and_gradcam.ipynb` — Loading saved `.keras` models, test-set evaluation, comparison tables, and Grad-CAM visualizations.

### 3. Loading Saved Models

Because `a3net.keras` uses a custom `ScaleWiseAttention` layer and models are compiled with a custom weighted BCE loss, load them for inference using `compile=False` and `custom_objects`:

```python
import tensorflow as tf

# Standard models (Baseline, ResNet, MS-ResNet)
ms_resnet = tf.keras.models.load_model("models/ms_resnet.keras", compile=False)

# A3Net (requires the ScaleWiseAttention class definition from the notebook)
a3net = tf.keras.models.load_model(
    "models/a3net.keras",
    custom_objects={"ScaleWiseAttention": ScaleWiseAttention},
    compile=False,
)
```

---

## Citation

If you find this code useful, please cite our work:

```bibtex
@misc{tressoldi2026chestmnist,
  author       = {Tressoldi, Andrea and Storgato, Mattia},
  title        = {Multi-Label Classification of Chest {X}-ray Pathologies on {ChestMNIST}},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/mattiastorgato/chestmnist-multilabel-classification}}
}
```
