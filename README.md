# GraDeCAR: Gradual Denoising by Contrastive Agreement-based Relabeling

[![Project Page](https://img.shields.io/badge/Project_Page-Interactive_Results_%26_Talk-0F5C6E?style=for-the-badge)](https://gayenmanish07.github.io/GraDeCAR/)
[![Paper PDF](https://img.shields.io/badge/WACVW_2026-CVF_Open_Access_PDF-161922?style=for-the-badge)](https://openaccess.thecvf.com/content/WACV2026W/P2P/papers/Gayen_GraDeCAR-_Gradual_Denoising_by_Contrastive_Agreement-based_Relabeling_for_Tackling_Label_WACVW_2026_paper.pdf)
[![Oral Talk](https://img.shields.io/badge/YouTube-Oral_Presentation-C86D2D?style=for-the-badge&logo=youtube&logoColor=white)](https://youtu.be/i6tUAJTw1lI)
[![Unit Tests](https://img.shields.io/github/actions/workflow/status/GayenManish07/GraDeCAR/tests.yml?branch=main&label=Tests&style=for-the-badge)](https://github.com/GayenManish07/GraDeCAR/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

> [!IMPORTANT]
> **Arriving from the paper?** Visit the **[GraDeCAR Project Page →](https://gayenmanish07.github.io/GraDeCAR/)** for the **WACVW 2026 Oral Presentation**, interactive benchmark charts (APTOS 2019 & HAM10000), noise-matrix visualizer, and ablation explorer — or read the **[CVF Open Access Paper (PDF)](https://openaccess.thecvf.com/content/WACV2026W/P2P/papers/Gayen_GraDeCAR-_Gradual_Denoising_by_Contrastive_Agreement-based_Relabeling_for_Tackling_Label_WACVW_2026_paper.pdf)**.

Official PyTorch implementation of **GraDeCAR** (*WACV Workshops 2026*, pp. 369–378) for robust medical image classification under severe label noise and class imbalance.

<p align="center">
  <img src="assets/arch_final.png" alt="GraDeCAR Architecture" width="85%"/>
</p>

## Method Summary (Implementation Blueprint)

GraDeCAR runs in four backbone-agnostic stages:

1. **Pristine Sample Identification (`identify_pristine_samples`):** Run 3-fold CV with early stopping (3 epochs/fold, EfficientNet-B5, Adam `lr=1e-4`) to obtain out-of-fold probabilities, then apply `cleanlab.filter.find_label_issues(..., return_indices_ranked_by='self_confidence')` to split training samples into confident ($`\mathcal{D}_c`$) and non-confident ($`\mathcal{D}_{nc}`$) sets.
2. **Dual-Branch Training (`models.py`, `main.py`):** Train two independent branches on $`\mathcal{D}_c`$ with no shared weights:
   - **CNN branch:** Discriminative classifier trained with Cross-Entropy loss.
   - **Contrastive branch:** Backbone encoder + linear head trained with Mixup ($`\alpha = 0.25`$) using the joint loss ($`\lambda_{\text{CE}} = 0.5`$, $`\tau = 0.07`$):

     ```math
     \mathcal{L}_{\text{CL}} = (1 - \lambda_{\text{CE}})\,\mathcal{L}_{\text{SupCon}} + \lambda_{\text{CE}}\,\mathcal{L}_{\text{CE}}
     ```

3. **Iterative Relabeling, Annealing & Retraining:** Over 10 rounds, evaluate both branches on $`\mathcal{D}_{nc}`$. Samples where both branches agree on the top class and mean softmax confidence exceeds `0.90` are relabeled and moved into $`\mathcal{D}_c`$. Training epochs decay linearly by 10% per round (`30 → 3` for APTOS; `50 → 5` for HAM10000). After Round 10, weights are reset and both branches are retrained from scratch on the final expanded $`\mathcal{D}_c`$.
4. **Late-Fusion Inference:** Average softmax outputs from both branches and take `argmax`:

   ```math
   p_{\text{final}} = \frac{1}{2}\left(p_{\text{CNN}} + p_{\text{CL}}\right)
   ```

## Repository Layout

```text
├── main.py                # Full training, CleanLab, relabeling, retraining & evaluation
├── models.py              # Backbones, ContrastiveWrapper, SupConLoss, Mixup
├── loader.py              # Generic CSV dataset loader (APTOS, HAM10000, custom) & RelabelableDataset
├── noise.py               # Symmetric, structured (ordinal), and pairflip label corruption
├── predict.py             # Standalone late-fusion inference from saved checkpoints
├── plot_logs.py           # Plot loss curves & confident-pool growth from training logs
├── scripts/               # Dataset split utility, noise sweeps & Table 5 ablation scripts
├── tests/                 # Unit tests for noise injection, loader, and log parsing
└── gradecar-website/      # GitHub Pages project website
```

## Installation

Tested with Python 3.11 and CUDA 12.4:

```bash
git clone https://github.com/GayenManish07/GraDeCAR.git
cd GraDeCAR
pip install -r requirements.txt
```

## Dataset Format

`loader.py` auto-detects flat (`images/`), split (`train/`, `val/`, `test/`), and Kaggle HAM10000 dual-part (`HAM10000_images_part_1/` + `HAM10000_images_part_2/`) folder layouts, common column names (`id_code,diagnosis` for [APTOS 2019](https://www.kaggle.com/competitions/aptos2019-blindness-detection), `image_id,dx` for [HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000), or any 2-column CSV via `--image_col`/`--label_col`), string class names, and missing image extensions:

```text
/path/to/dataset/
├── train.csv
├── val.csv          # optional (pass via --val_csv)
├── test.csv
└── images/          # or train/val/test/, or HAM10000_images_part_1/ + HAM10000_images_part_2/
```

### Preparing Stratified Splits (APTOS 2019 & HAM10000)

Kaggle provides APTOS 2019 (`3,662` labeled images) and HAM10000 (`10,015` labeled images) as single CSV files. Use `scripts/prepare_splits.py` to generate stratified splits matching the paper:

```bash
# APTOS 2019: 80% / 10% / 10% stratified (2,929 train / 367 val / 366 test)
python scripts/prepare_splits.py --input_csv /path/to/aptos_raw/train.csv \
    --output_dir /path/to/aptos_2019 --train_ratio 0.8 --val_ratio 0.1 --test_ratio 0.1 --seed 7

# HAM10000: 80% / 20% stratified (8,012 train / 2,003 test)
python scripts/prepare_splits.py --input_csv /path/to/ham10000_raw/HAM10000_metadata.csv \
    --output_dir /path/to/ham10000 --train_ratio 0.8 --val_ratio 0.0 --test_ratio 0.2 --seed 7
```

## Usage

Replace `/path/to/...` with your local dataset path.

### Train on APTOS 2019 (5 classes, ordinal)

```bash
python main.py \
    --data_dir /path/to/aptos_2019 \
    --num_classes 5 \
    --noise_type structured \
    --noise_rate 0.3 \
    --batch_size 32 \
    --n_epochs 30 \
    --seed 7 \
    --output_dir ./outputs/aptos_str_0.3
```

### Train on HAM10000 (7 classes, non-ordinal)

```bash
python main.py \
    --data_dir /path/to/ham10000 \
    --num_classes 7 \
    --noise_type symmetric \
    --noise_rate 0.3 \
    --batch_size 32 \
    --n_epochs 50 \
    --no_qwk \
    --seed 7 \
    --output_dir ./outputs/ham10000_sym_0.3
```

### Custom Dataset (No Synthetic Noise) & Ablations

```bash
# Real-world noisy dataset (disable synthetic corruption)
python main.py --data_dir /path/to/custom --image_col filename --label_col label \
    --num_classes 4 --noise_type none --noise_rate 0.0

# Ablations (Table 5): --mode {dual,only_cnn,only_contrastive,both_cnns}
python main.py --data_dir /path/to/aptos_2019 --noise_type symmetric --noise_rate 0.3 --mode only_cnn
python main.py --data_dir /path/to/aptos_2019 --noise_type symmetric --noise_rate 0.3 --no_annealing
python main.py --data_dir /path/to/aptos_2019 --noise_type symmetric --noise_rate 0.3 --no_retraining
python main.py --data_dir /path/to/aptos_2019 --noise_type symmetric --noise_rate 0.3 --mixup_alpha 0.0

# Full paper sweeps
DATA_DIR=/path/to/aptos_2019 bash scripts/run_aptos_structured.sh
DATA_DIR=/path/to/aptos_2019 bash scripts/run_aptos_symmetric.sh
DATA_DIR=/path/to/ham10000   bash scripts/run_ham10000.sh
DATA_DIR=/path/to/aptos_2019 bash scripts/run_ablations.sh
```

### Inference, Log Plotting & Tests

```bash
# Run late-fusion inference (add --unlabeled for CSVs without ground-truth labels)
python predict.py \
    --checkpoint ./outputs/aptos_str_0.3/checkpoints/gradecar_dual_structured_0.3_seed7.pt \
    --data_dir /path/to/aptos_2019 \
    --csv_file /path/to/aptos_2019/test.csv \
    --output_csv ./outputs/predictions.csv

# Plot loss & confident-pool curves from a saved log
python plot_logs.py --log_file ./outputs/train.log --output_dir ./plots

# Run unit tests
python -m unittest discover -s tests -v
```

### Key Arguments

| Flag | Default | Notes |
| :--- | :--- | :--- |
| `--data_dir`, `--val_csv`, `--output_dir` | `/path/to/dataset`, `None`, `./outputs` | Input dataset root, optional validation CSV, and output folder |
| `--noise_type`, `--noise_rate` | `structured`, `0.3` | `none`, `symmetric`, `structured`, or `pairflip` |
| `--cleanlab_backbone`, `--contrastive_backbone`, `--cnn_backbone` | `efficientnet_b5`, `efficientnet_b5`, `resnet152` | Any of `efficientnet_b5`, `efficientnet_b7`, `resnet152`, `resnet50`, `convnext_tiny` |
| `--n_epochs`, `--contrastive_rounds`, `--batch_size`, `--lr` | `30`, `10`, `32`, `1e-4` | Core training schedule (`--n_epochs 50` for HAM10000) |
| `--confidence_threshold`, `--mixup_alpha`, `--lambda_ce`, `--temperature` | `0.9`, `0.25`, `0.5`, `0.07` | Relabeling & contrastive loss hyperparameters |
| `--mode`, `--no_annealing`, `--no_retraining`, `--no_qwk`, `--seed` | `dual`, `False`, `False`, `False`, `7` | Ablation toggles, metric control, and reproducibility |

## Citation

```bibtex
@InProceedings{Gayen_2026_WACVW,
    author    = {Gayen, Manish and Das, Samiran and Bhattacharya, Shubhobrata},
    title     = {{GraDeCAR}- Gradual Denoising by Contrastive Agreement-based Relabeling for Tackling Label Noise in Medical Imaging},
    booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV) Workshops},
    month     = {March},
    year      = {2026},
    pages     = {369--378}
}
```

## License

Released under the [MIT License](LICENSE).
