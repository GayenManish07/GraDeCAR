<div align="center">

# GraDeCAR: Gradual Denoising by Contrastive Agreement-based Relabeling for Tackling Label Noise in Medical Imaging

**WACV Workshops (WACVW) 2026**

Manish Gayen<sup>1</sup> &nbsp;·&nbsp; Samiran Das<sup>1</sup> &nbsp;·&nbsp; Shubhobrata Bhattacharya<sup>2</sup>

<sup>1</sup>Data Science and Engineering Department, IISER Bhopal, India &nbsp;|&nbsp; <sup>2</sup>IIT Kharagpur, India

[![Conference](https://img.shields.io/badge/WACVW-2026-blue.svg)](https://openaccess.thecvf.com/)
[![Framework](https://img.shields.io/badge/PyTorch-2.5+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Project Page](https://img.shields.io/badge/Project-Website-indigo.svg)](https://gayenmanish07.github.io/GraDeCAR/)

</div>

---

Official PyTorch implementation of **GraDeCAR** (*Gradual Denoising by Contrastive Agreement-based Relabeling*), a noise-robust learning framework designed to handle severe label corruption and heavy class imbalance in medical image classification.

Across structured and symmetric label noise (10%–50%) on **APTOS 2019** and **HAM10000**, GraDeCAR achieves up to **+5% average macro-F1 improvement** over state-of-the-art Learning-with-Noisy-Labels (LNL) baselines (and **+8–10 macro-F1 points** under medium-to-high noise).

<p align="center">
  <img src="assets/arch_final.png" alt="Overall schematic of the GraDeCAR framework" width="90%"/>
  <br/>
  <em>Figure 1: Overall schematic of the Gradual Denoising by Contrastive Agreement-based Relabeling (GraDeCAR) framework.</em>
</p>

---

## Table of Contents

1. [Method & Blueprint to Implement GraDeCAR Yourself](#method--blueprint-to-implement-gradecar-yourself)
2. [Repository Structure](#repository-structure)
3. [Installation](#installation)
4. [Dataset Preparation](#dataset-preparation)
5. [Running Experiments](#running-experiments)
6. [Standalone Inference & Log Plotting](#standalone-inference--log-plotting)
7. [CLI Reference](#cli-reference)
8. [Benchmark Results (WACVW 2026)](#benchmark-results-wacvw-2026)
9. [Citation](#citation)
10. [License](#license)

---

## Method & Blueprint to Implement GraDeCAR Yourself

GraDeCAR is backbone-agnostic and can be implemented in any deep learning framework using four modular stages. Everything needed to re-implement the method from scratch is summarized below.

### Stage 1: Pristine Sample Identification (Early-Stopping K-Fold CleanLab)

<p align="center">
  <img src="assets/full_arch_new.png" alt="Identification of confident samples using CleanLab" width="75%"/>
  <br/>
  <em>Figure 2: K-fold cross-validation with early stopping and CleanLab to separate initial confident (pristine) samples from potentially noisy samples.</em>
</p>

1. Split the noisy training set $\mathcal{D} = \{(x_i, \tilde{y}_i)\}_{i=1}^{N}$ into $K = 3$ folds.
2. For each fold $k \in \{1, \dots, K\}$:
   - Initialize an independent ImageNet-pretrained backbone (EfficientNet-B5 in our experiments) with an $n$-class linear classifier (`Dropout(0.4)` + `Linear`).
   - Train with Adam ($\text{lr} = 10^{-4}$) and standard cross-entropy for **only 3 epochs** (early stopping captures clean patterns before memorizing noisy labels).
   - Predict out-of-fold softmax probability vectors $P_i \in \Delta^{C-1}$ on the held-out fold.
3. Combine out-of-fold probabilities across all $N$ samples and apply **CleanLab** (`find_label_issues(labels, probs, return_indices_ranked_by='self_confidence')`) to partition $\mathcal{D}$ into two disjoint sets:
   - **Confident (pristine) set** $\mathcal{D}_c$: samples not flagged as label issues.
   - **Non-confident set** $\mathcal{D}_{nc} = \mathcal{D} \setminus \mathcal{D}_c$: candidate noisy samples held out from early training.

---

### Stage 2: Parallel Training of Two Complementary Branches

GraDeCAR trains **two independent models with distinct inductive biases** (no shared weights) exclusively on the current confident set $\mathcal{D}_c$:

1. **Discriminative CNN Branch ($f_{\text{CNN}}$):**
   - Pretrained CNN backbone with an $n$-class classification layer.
   - Trained directly on confident batches $(x, y) \sim \mathcal{D}_c$ using standard Cross-Entropy loss $\mathcal{L}_{\text{CE}}$ and Adam ($\text{lr} = 10^{-4}$).

2. **Contrastive Learning Branch ($f_{\text{CL}}$):**
   - Pretrained backbone encoder paired with a classification head (see `ContrastiveWrapper` in [models.py](models.py)).
   - Trained with **Mixup** augmentation ($\alpha = 0.25$):

     $$\tilde{x} = \lambda x_i + (1 - \lambda) x_j, \qquad \lambda \sim \text{Beta}(\alpha, \alpha)$$

   - Optimizes a weighted combination of **Supervised Contrastive Loss** ($\mathcal{L}_C$, temperature $\tau = 0.07$) and **Cross-Entropy Loss** ($\mathcal{L}_{\text{CE}}$):

     $$\mathcal{L}_C(z, y) = \sum_{i \in I} \frac{-1}{|P(i)|} \sum_{p \in P(i)} \log \frac{\exp(z_i \cdot z_p / \tau)}{\sum_{a \in A(i)} \exp(z_i \cdot z_a / \tau)}$$

     $$\mathcal{L}_C^{\text{mix}} = \lambda \mathcal{L}_C(\tilde{z}, y_a) + (1 - \lambda)\mathcal{L}_C(\tilde{z}, y_b)$$

     $$\mathcal{L}_{\text{CE}}^{\text{mix}} = \lambda \mathcal{L}_{\text{CE}}(\hat{y}, y_a) + (1 - \lambda)\mathcal{L}_{\text{CE}}(\hat{y}, y_b)$$

     $$\mathcal{L}_{\text{CL}} = (1 - \lambda_{\text{CE}})\,\mathcal{L}_C^{\text{mix}} + \lambda_{\text{CE}}\,\mathcal{L}_{\text{CE}}^{\text{mix}}, \qquad \lambda_{\text{CE}} = 0.5$$

   where $P(i) = \{p \in A(i) : y_p = y_i\}$ is the set of positive peers for anchor $i$ and $A(i) = I \setminus \{i\}$ excludes self-contrast.

---

### Stage 3: Conservative Agreement-Based Relabeling, Epoch Annealing & Final Retraining

<p align="center">
  <img src="assets/training_relabelling.png" alt="Iterative training and relabeling mechanism of GraDeCAR" width="65%"/>
  <br/>
  <em>Figure 3: Iterative dual-model training and conservative agreement-based relabeling loop.</em>
</p>

1. **Agreement-Based Relabeling:** After training both branches in round $r \in \{1, \dots, R\}$ ($R = 10$), evaluate both models on every sample $x_i \in \mathcal{D}_{nc}$:
   - Let $\hat{y}_i^{(1)}, c_i^{(1)} = \arg\max p_{\text{CL}}(x_i),\ \max p_{\text{CL}}(x_i)$ and $\hat{y}_i^{(2)}, c_i^{(2)} = \arg\max p_{\text{CNN}}(x_i),\ \max p_{\text{CNN}}(x_i)$.
   - Accept $x_i$ **only if both branches agree on the predicted class AND their mean confidence exceeds $\gamma = 0.90$**:

     $$\hat{y}_i^{(1)} = \hat{y}_i^{(2)} \quad \text{and} \quad \frac{c_i^{(1)} + c_i^{(2)}}{2} > 0.90$$

   - Update the label of every accepted sample to $\hat{y}_i^{(1)}$ and move it from $\mathcal{D}_{nc}$ into $\mathcal{D}_c$, progressively expanding the clean training distribution.

2. **Linear Epoch Annealing (10% Decay per Round):** Because late-round remaining samples are harder and more ambiguous, training epochs decrease linearly by 10% of $E_0$ each round to prevent overfitting late pseudo-labels:

   $$E_r = \max\!\Big(1,\; E_0 - \lfloor 0.10 \cdot E_0 \rfloor \cdot (r - 1)\Big), \qquad r = 1, \dots, R$$

   - For APTOS 2019 ($E_0 = 30, R = 10$): `[30, 27, 24, 21, 18, 15, 12, 9, 6, 3]`.
   - For HAM10000 ($E_0 = 50, R = 10$): `[50, 45, 40, 35, 30, 25, 20, 15, 10, 5]`.

3. **Final Retraining from Reset Weights:** Once all $R$ relabeling rounds conclude, reset both models' weights to fresh ImageNet-pretrained initializations (discarding biases accumulated during early noisy rounds) and retrain both models on the largest final confident dataset $\mathcal{D}_c$.

---

### Stage 4: Late-Fusion Inference & Evaluation Metrics

At test time, average the softmax probability distributions from both branches element-wise:

$$p_{\text{final}}(x) = \frac{1}{2}\Big(p_{\text{CNN}}(x) + p_{\text{CL}}(x)\Big), \qquad \hat{y} = \arg\max_c\, p_{\text{final}}(x)_c$$

We evaluate with **Accuracy**, **Macro-Averaged F1** (crucial under medical class imbalance), and **Quadratic Weighted Kappa (QWK)** for ordinal grading datasets such as APTOS 2019:

$$\text{QWK} = 1 - \frac{\sum_{i,j} w_{ij}\hat{E}_{ij}}{\sum_{i,j} w_{ij}E_{ij}}, \qquad w_{ij} = \frac{(i - j)^2}{(C - 1)^2}$$

---

### End-to-End Pseudocode

```text
Algorithm: GraDeCAR
Input: Noisy training set D = {(x_i, y_i)}, rounds R=10, initial epochs E_0,
       threshold gamma=0.90, mixup alpha=0.25, temperature tau=0.07, lambda_ce=0.5

1. Stage 1 — Pristine Identification:
   Run K=3 fold CV with early stopping (3 epochs/fold) to get out-of-fold probs P.
   Flag noisy indices via CleanLab(y, P) -> split D into confident D_c and non-confident D_nc.

2. Initialize two independent models: Contrastive branch f_CL and CNN branch f_CNN.

3. Stage 2 & 3 — Iterative Denoising:
   for r = 1 to R:
       E_r = max(1, E_0 - floor(0.10 * E_0) * (r - 1))
       Train f_CL on D_c for E_r epochs with Mixup(alpha) and (1 - lambda_ce)*SupCon + lambda_ce*CE
       Train f_CNN on D_c for E_r epochs with CrossEntropy
       for each x_i in D_nc:
           p1 = softmax(f_CL(x_i)); p2 = softmax(f_CNN(x_i))
           if argmax(p1) == argmax(p2) and 0.5 * (max(p1) + max(p2)) > gamma:
               y_i <- argmax(p1)
               Move (x_i, y_i) from D_nc to D_c

4. Final Retraining:
   Reset f_CL and f_CNN to fresh ImageNet-pretrained weights.
   Retrain f_CL and f_CNN on final expanded D_c for E_0 epochs.

5. Stage 4 — Inference:
   For test image x: return argmax( 0.5 * (softmax(f_CNN(x)) + softmax(f_CL(x))) )
```

### Synthetic Label Noise Protocol (Section 4.2)

For reproducible benchmarking when ground-truth real-world noise labels are unavailable, [noise.py](noise.py) injects corruption into the **training split only** using transition matrix $P \in \mathbb{R}^{C \times C}$ (test labels remain clean):

- **Symmetric Noise** (rate $\eta$): $P_{ii} = 1 - \eta$, and $P_{ij} = \frac{\eta}{C - 1}$ for all $j \neq i$.
- **Structured (Ordinal) Noise** (rate $\eta$, for ordinal datasets like APTOS 2019): $P_{ii} \propto 1 - \eta$, adjacent classes ($|i - j| = 1$) receive $\frac{0.8\eta}{2}$, distant classes ($|i - j| > 1$) receive $\frac{0.2\eta}{C - 2}$, and each row is normalized to sum to 1.

### Default Hyperparameters

| Hyperparameter | APTOS 2019 | HAM10000 | Flag |
| :--- | :---: | :---: | :--- |
| Image resolution | $224 \times 224$ | $224 \times 224$ | `--image_size` |
| Number of classes | 5 (ordinal) | 7 (non-ordinal) | `--num_classes` |
| Optimizer & learning rate | Adam, `1e-4` | Adam, `1e-4` | `--lr` |
| Batch size | 32 | 32 | `--batch_size` |
| CleanLab K-fold / epochs | 3 folds / 3 epochs | 3 folds / 3 epochs | `--k_folds`, `--cleanlab_epochs` |
| Initial epochs ($E_0$) | 30 | 50 | `--n_epochs` |
| Relabeling rounds ($R$) | 10 | 10 | `--contrastive_rounds` |
| Annealing schedule | 10% linear decay/round | 10% linear decay/round | `--no_annealing` |
| Agreement threshold ($\gamma$) | 0.90 | 0.90 | `--confidence_threshold` |
| Mixup $\alpha$ | 0.25 | 0.25 | `--mixup_alpha` |
| Loss weight $\lambda_{\text{CE}}$ / $\tau$ | 0.5 / 0.07 | 0.5 / 0.07 | `--lambda_ce`, `--temperature` |
| Random seed | 7 | 7 | `--seed` |

> **Note on backbones:** GraDeCAR is backbone-agnostic. You can swap backbones freely via `--cleanlab_backbone`, `--contrastive_backbone`, and `--cnn_backbone` (`efficientnet_b5`, `efficientnet_b7`, `resnet152`, `resnet50`, `convnext_tiny`).

---

## Repository Structure

```text
.
├── assets/                       # Architecture diagrams used in README
│   ├── arch_final.png
│   ├── full_arch_new.png
│   └── training_relabelling.png
├── scripts/                      # Ready-to-run shell scripts for all paper tables
│   ├── run_aptos_structured.sh
│   ├── run_aptos_symmetric.sh
│   ├── run_ham10000.sh
│   └── run_ablations.sh
├── tests/
│   └── test_loader_and_utils.py  # Unit tests for noise matrices, loader, annealing & logs
├── gradecar-website/             # Project webpage (deployed via GitHub Pages)
├── noise.py                      # Symmetric, structured, and pairflip transition matrices
├── loader.py                     # Generic CSV medical image loader & RelabelableDataset
├── models.py                     # Backbone builders, ContrastiveWrapper, SupConLoss, Mixup
├── main.py                       # Full GraDeCAR training, relabeling, retraining & eval pipeline
├── predict.py                    # Standalone late-fusion inference from saved checkpoints
├── plot_logs.py                  # Loss & confident-pool curve plotting utility
├── requirements.txt
└── LICENSE
```

---

## Installation

Tested with **Python 3.11** and **CUDA 12.4** (also compatible with newer Python 3.x + PyTorch 2.x installations).

```bash
git clone https://github.com/GayenManish07/GraDeCAR.git
cd GraDeCAR

# Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

> If you need a specific CUDA build of PyTorch, install `torch` and `torchvision` first from [pytorch.org](https://pytorch.org/get-started/locally/), then install the remaining packages from `requirements.txt`.

---

## Dataset Preparation

### Supported Directory Layouts

`loader.py` automatically detects **either** of the two layouts below:

**Layout A — Shared `images/` directory:**
```text
/path/to/dataset/
├── train.csv
├── val.csv          # optional
├── test.csv
└── images/
    ├── image1.png
    ├── image2.png
    └── ...
```

**Layout B — Split subdirectories (`train/`, `val/`, `test/`):**
```text
/path/to/dataset/
├── train.csv
├── test.csv
├── train/
│   └── ...
└── test/
    └── ...
```

### CSV Format

`loader.py` auto-detects common column names (`id_code,diagnosis` for APTOS 2019, `image_id,dx` for HAM10000, or `image,label`), or you can specify custom column names with `--image_col` and `--label_col`. String class labels (such as HAM10000 diagnostic codes) are automatically mapped to deterministic integer IDs `0..C-1`, and missing file extensions (`.png`, `.jpg`, `.jpeg`, etc.) are resolved automatically.

### Datasets Used in the Paper

| Dataset | Source | Classes | Imbalance Distribution (Table 1) |
| :--- | :--- | :---: | :--- |
| **APTOS 2019** | [Kaggle Competition](https://www.kaggle.com/competitions/aptos2019-blindness-detection) | 5 (ordinal DR grades 0–4) | Grade 0: `1805`, Grade 1: `370`, Grade 2: `999`, Grade 3: `193`, Grade 4: `295` |
| **HAM10000** | [Harvard Dataverse / Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) | 7 skin lesion classes | NV: `6705`, MEL: `1113`, BKL: `1099`, BCC: `514`, AKIEC: `327`, VASC: `142`, DF: `115` |

---

## Running Experiments

Replace `/path/to/...` placeholders with your local dataset directories.

### 1. APTOS 2019 (Structured or Symmetric Noise)

```bash
# Structured noise (rate 0.3)
python main.py \
    --data_dir /path/to/aptos_2019 \
    --num_classes 5 \
    --noise_type structured \
    --noise_rate 0.3 \
    --batch_size 32 \
    --n_epochs 30 \
    --contrastive_rounds 10 \
    --seed 7 \
    --output_dir ./outputs/aptos_structured_0.3

# Symmetric noise (rate 0.3)
python main.py \
    --data_dir /path/to/aptos_2019 \
    --num_classes 5 \
    --noise_type symmetric \
    --noise_rate 0.3 \
    --batch_size 32 \
    --n_epochs 30 \
    --contrastive_rounds 10 \
    --seed 7 \
    --output_dir ./outputs/aptos_symmetric_0.3
```

### 2. HAM10000 (7 Classes, Non-Ordinal)

```bash
python main.py \
    --data_dir /path/to/ham10000 \
    --num_classes 7 \
    --noise_type symmetric \
    --noise_rate 0.3 \
    --batch_size 32 \
    --n_epochs 50 \
    --contrastive_rounds 10 \
    --no_qwk \
    --seed 7 \
    --output_dir ./outputs/ham10000_symmetric_0.3
```

### 3. Your Own Real-World Noisy Medical Dataset (No Synthetic Corruption)

If your dataset already has real-world annotation noise and you do **not** want synthetic corruption injected, pass `--noise_type none`:

```bash
python main.py \
    --data_dir /path/to/custom_dataset \
    --train_csv /path/to/custom_dataset/train.csv \
    --test_csv /path/to/custom_dataset/test.csv \
    --image_col filename \
    --label_col class_id \
    --num_classes 4 \
    --noise_type none \
    --noise_rate 0.0 \
    --output_dir ./outputs/custom_run
```

### 4. Reproducing Paper Sweeps & Table 5 Ablations

Convenience shell scripts are provided in [scripts/](scripts/):

```bash
# Full noise sweeps (0.1 to 0.5)
DATA_DIR=/path/to/aptos_2019 bash scripts/run_aptos_structured.sh
DATA_DIR=/path/to/aptos_2019 bash scripts/run_aptos_symmetric.sh
DATA_DIR=/path/to/ham10000   bash scripts/run_ham10000.sh

# Table 5 ablation suite (only_cnn, only_contrastive, both_cnns, no_annealing, no_retraining, no_mixup)
DATA_DIR=/path/to/aptos_2019 bash scripts/run_ablations.sh
```

Or run any single Table 5 ablation directly:

```bash
python main.py --data_dir /path/to/aptos_2019 --noise_type symmetric --noise_rate 0.3 --mode only_cnn
python main.py --data_dir /path/to/aptos_2019 --noise_type symmetric --noise_rate 0.3 --mode only_contrastive
python main.py --data_dir /path/to/aptos_2019 --noise_type symmetric --noise_rate 0.3 --mode both_cnns
python main.py --data_dir /path/to/aptos_2019 --noise_type symmetric --noise_rate 0.3 --no_annealing
python main.py --data_dir /path/to/aptos_2019 --noise_type symmetric --noise_rate 0.3 --no_retraining
python main.py --data_dir /path/to/aptos_2019 --noise_type symmetric --noise_rate 0.3 --mixup_alpha 0.0
```

### Output Artifacts

All generated files are saved cleanly inside `--output_dir`:
- `predictions_<noise>_rate_<rate>_<mode>.csv`: Test predictions (`SampleIndex, ImageName, PredictedLabel, Confidence`).
- `confidence_logs_<noise>_<rate>.csv`: Per-round agreement logs (`Round, SampleIndex, OriginalLabel, PredictedLabel, Confidence, Status`).
- `confident_samples_<noise>_<rate>.csv`: Initial Stage 1 CleanLab pristine indices.
- `noisy_labels_<noise>_<rate>.csv`: Ground-truth vs. synthetically corrupted training labels.
- `cleanlab_outputs_<noise>_<rate>_seed<seed>.pkl`: Cached CleanLab indices for fast re-runs.
- `checkpoints/gradecar_<mode>_<noise>_<rate>_seed<seed>.pt`: Trained dual-model checkpoint and config.

---

## Standalone Inference & Log Plotting

### Inference on New or Unlabeled Images

```bash
# Labeled test evaluation
python predict.py \
    --checkpoint ./outputs/aptos_structured_0.3/checkpoints/gradecar_dual_structured_0.3_seed7.pt \
    --data_dir /path/to/aptos_2019 \
    --csv_file /path/to/aptos_2019/test.csv \
    --output_csv ./outputs/test_predictions.csv

# Unlabeled deployment/inference CSV
python predict.py \
    --checkpoint ./outputs/aptos_structured_0.3/checkpoints/gradecar_dual_structured_0.3_seed7.pt \
    --data_dir /path/to/new_images_root \
    --csv_file /path/to/new_images.csv \
    --unlabeled \
    --output_csv ./outputs/new_predictions.csv
```

### Plotting Training Curves & Confident-Pool Growth

```bash
python plot_logs.py --log_file ./outputs/aptos_structured/structured_0.3.log --output_dir ./plots
```

Generates `loss_per_round.png`, `loss_per_epoch.png`, and `confident_pool_growth.png`.

### Running Unit Tests

```bash
python -m unittest discover -s tests -v
```

---

## CLI Reference

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--data_dir` | `/path/to/dataset` | Root directory containing CSV splits and image folder(s) |
| `--train_csv`, `--test_csv` | `<data_dir>/train.csv`, `test.csv` | Explicit paths to train/test CSVs |
| `--images_dir` | Auto-detected | Explicit path to images folder (overrides `train/`/`test/`/`images/` detection) |
| `--image_col`, `--label_col` | Auto-detected | CSV column names for image filenames and labels |
| `--output_dir` | `./outputs` | Output directory for CSVs, logs, caches, and checkpoints |
| `--num_classes` | `5` | Number of target classes |
| `--image_size` | `224` | Spatial image resolution |
| `--noise_type` | `structured` | `none`, `symmetric`, `structured`, or `pairflip` |
| `--noise_rate` | `0.3` | Synthetic noise rate in `[0.0, 1.0)` |
| `--mode` | `dual` | `dual`, `only_cnn`, `only_contrastive`, or `both_cnns` |
| `--cleanlab_backbone` | `efficientnet_b5` | Stage 1 CleanLab backbone |
| `--contrastive_backbone` | `efficientnet_b5` | Contrastive branch backbone |
| `--cnn_backbone` | `resnet152` | Discriminative CNN branch backbone |
| `--batch_size` | `32` | Mini-batch size |
| `--num_workers` | `4` | DataLoader workers |
| `--lr` | `1e-4` | Adam learning rate |
| `--k_folds`, `--cleanlab_epochs` | `3`, `3` | CleanLab cross-validation folds and early-stopping epochs |
| `--n_epochs` | `30` | Initial training epochs in Round 1 |
| `--contrastive_rounds` | `10` | Number of iterative relabeling rounds |
| `--confidence_threshold` | `0.9` | Agreement confidence threshold $\gamma$ |
| `--mixup_alpha` | `0.25` | Beta parameter $\alpha$ for Mixup (`0.0` disables Mixup) |
| `--lambda_ce`, `--temperature` | `0.5`, `0.07` | Contrastive CE weighting and SupCon temperature $\tau$ |
| `--no_annealing` | `False` | Disable 10% linear epoch decay |
| `--no_retraining` | `False` | Skip final from-scratch retraining stage |
| `--retrain_epochs` | `--n_epochs` | Number of epochs for final retraining |
| `--no_qwk` | `False` | Omit QWK metric (for non-ordinal datasets) |
| `--seed` | `7` | Global random seed |

---

## Benchmark Results (WACVW 2026)

### APTOS 2019 — Structured & Symmetric Label Noise (Tables 2 & 3)

| Noise Rate | Method | Structured Acc ↑ | Structured Macro-F1 ↑ | Structured QWK ↑ | Symmetric Acc ↑ | Symmetric Macro-F1 ↑ | Symmetric QWK ↑ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.1** | CleanLab | 0.7459 | 0.4658 | 0.7154 | 0.7550 | 0.4595 | 0.7721 |
| | Co-correcting | 0.7466 | 0.3310 | 0.7790 | 0.7650 | 0.4140 | **0.7990** |
| | **GraDeCAR (Ours)** | **0.7705** | **0.4931** | **0.7807** | **0.7705** | **0.4931** | 0.7886 |
| **0.2** | CleanLab | 0.7295 | 0.4320 | 0.6862 | 0.7432 | 0.4803 | 0.7523 |
| | Co-correcting | 0.7575 | 0.3460 | 0.7960 | 0.7611 | 0.3950 | **0.7940** |
| | **GraDeCAR (Ours)** | **0.7705** | **0.5548** | **0.8068** | **0.7650** | **0.5012** | 0.7876 |
| **0.3** | CleanLab | 0.7514 | 0.4715 | 0.7590 | 0.7167 | 0.4604 | 0.7076 |
| | Co-correcting | 0.7493 | 0.3320 | **0.7830** | 0.7484 | 0.3720 | 0.7810 |
| | **GraDeCAR (Ours)** | **0.7650** | **0.5456** | 0.7552 | **0.7577** | **0.4768** | **0.7845** |
| **0.4** | CleanLab | 0.7322 | 0.4485 | 0.7446 | 0.7267 | 0.4607 | 0.7196 |
| | Co-correcting | 0.7548 | 0.3330 | 0.7870 | 0.7436 | 0.3540 | **0.7770** |
| | **GraDeCAR (Ours)** | **0.7623** | **0.4946** | **0.7959** | **0.7495** | **0.4641** | 0.7722 |
| **0.5** | CleanLab | 0.6612 | 0.4438 | 0.6632 | 0.6958 | 0.4413 | 0.7128 |
| | Co-correcting | **0.7547** | 0.3350 | **0.7950** | **0.7491** | 0.3610 | **0.7790** |
| | **GraDeCAR (Ours)** | 0.7240 | **0.4479** | 0.7518 | 0.7240 | **0.4564** | 0.7512 |

### HAM10000 — Symmetric Label Noise (Table 4)

| Noise Rate | ActiveNegLoss (Acc / F1) | Co-Teaching (Acc / F1) | Co-Correcting (Acc / F1) | PSSCL (Acc / F1) | CleanLab (Acc / F1) | **GraDeCAR (Acc / F1)** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.1** | 0.7368 / 0.3882 | 0.7303 / 0.3413 | 0.7305 / 0.2020 | 0.6321 / 0.2903 | 0.8163 / 0.6223 | **0.8263 / 0.6769** |
| **0.2** | 0.7259 / 0.3221 | 0.7233 / 0.3325 | 0.7125 / 0.1860 | 0.6061 / 0.2522 | 0.8023 / 0.6137 | **0.8193 / 0.6517** |
| **0.3** | 0.7259 / 0.3993 | 0.7223 / 0.3294 | 0.7060 / 0.1710 | 0.6850 / 0.2321 | 0.7928 / 0.5126 | **0.7963 / 0.5562** |
| **0.4** | 0.7458 / 0.4463 | 0.7001 / 0.2460 | 0.6846 / 0.1430 | 0.7064 / 0.2433 | 0.7649 / 0.4538 | **0.8003 / 0.5617** |
| **0.5** | 0.7523 / 0.4563 | 0.6941 / 0.2267 | 0.6726 / 0.1170 | 0.7089 / 0.2435 | 0.7419 / 0.3563 | **0.7803 / 0.4769** |

### Ablation Study on APTOS 2019 Symmetric Noise (Table 5 — Macro-F1)

| Configuration | 0.1 | 0.3 | 0.5 |
| :--- | :---: | :---: | :---: |
| Only CNN | 0.4802 | 0.4413 | 0.3743 |
| Only Contrastive | 0.4255 | 0.4459 | 0.4046 |
| Both CNNs | 0.4824 | 0.4821 | 0.4147 |
| No Annealing | **0.5031** | **0.4887** | 0.3893 |
| No Retraining | 0.4953 | 0.4546 | 0.3943 |
| No MixUp | 0.4859 | 0.4106 | 0.3622 |
| **GraDeCAR (Full)** | 0.4931 | 0.4768 | **0.4564** |

---

## Citation

If you find this work or codebase useful in your research, please cite our WACV 2026 Workshop paper:

```bibtex
@InProceedings{Gayen_2026_WACVW,
    author    = {Gayen, Manish and Das, Samiran and Bhattacharya, Shubhobrata},
    title     = {GraDeCAR- Gradual Denoising by Contrastive Agreement-based Relabeling for Tackling Label Noise in Medical Imaging},
    booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV) Workshops},
    month     = {March},
    year      = {2026},
    pages     = {369--378}
}
```

---

## License

This project is released under the [MIT License](LICENSE).
