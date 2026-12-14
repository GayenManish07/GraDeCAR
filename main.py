"""GraDeCAR: Gradual Denoising by Contrastive Agreement-based Relabeling.

Official training and evaluation pipeline for the WACVW 2026 paper:
"GraDeCAR: Gradual Denoising by Contrastive Agreement-based Relabeling
for Tackling Label Noise in Medical Imaging".
"""

import argparse
import csv
import os
import pickle
import random
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from cleanlab.filter import find_label_issues
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from loader import MedicalImageDataset, RelabelableDataset
from models import (
    SUPPORTED_BACKBONES,
    ContrastiveWrapper,
    SupConLoss,
    get_cleanlab_model,
    get_cnn_model,
    get_contrastive_model,
    mixup_data,
)


def set_seed(seed: int) -> None:
    """Set random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_epoch_schedule(
    initial_epochs: int,
    num_rounds: int,
    anneal: bool = True,
    decay_fraction: float = 0.10,
) -> List[int]:
    """Compute per-round training epochs with optional 10% linear annealing."""
    initial_epochs = max(1, int(initial_epochs))
    if not anneal:
        return [initial_epochs for _ in range(num_rounds)]

    decay_per_round = int(decay_fraction * initial_epochs)
    return [max(1, initial_epochs - decay_per_round * r) for r in range(num_rounds)]


def build_transforms(image_size: int = 224) -> transforms.Compose:
    """Build standard resize + normalization transform pipeline.

    Uses the exact channel normalization constants from the published experiments.
    """
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ]
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GraDeCAR: Gradual Denoising by Contrastive Agreement-based Relabeling"
    )

    # Paths (replace placeholders with your local dataset directories)
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/path/to/dataset",
        help="Root directory containing CSV splits and image folder(s).",
    )
    parser.add_argument(
        "--train_csv",
        type=str,
        default=None,
        help="Path to training CSV (defaults to <data_dir>/train.csv).",
    )
    parser.add_argument(
        "--val_csv",
        type=str,
        default=None,
        help="Optional validation CSV for per-round monitoring (if provided, test_csv is used only for final evaluation).",
    )
    parser.add_argument(
        "--test_csv",
        type=str,
        default=None,
        help="Path to test CSV (defaults to <data_dir>/test.csv).",
    )
    parser.add_argument(
        "--images_dir",
        type=str,
        default=None,
        help="Optional shared images directory (overrides auto-detection of train/test/images).",
    )
    parser.add_argument(
        "--image_col",
        type=str,
        default=None,
        help="CSV column name for image filenames (auto-detected if omitted).",
    )
    parser.add_argument(
        "--label_col",
        type=str,
        default=None,
        help="CSV column name for class labels (auto-detected if omitted).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs",
        help="Directory for logs, CleanLab cache, predictions, and model checkpoints.",
    )
    parser.add_argument(
        "--cleanlab_cache_path",
        type=str,
        default=None,
        help="Optional explicit path to save/load CleanLab confident indices (.pkl).",
    )

    # Dataset & noise settings
    parser.add_argument(
        "--num_classes",
        type=int,
        default=5,
        help="Number of classes (5 for APTOS 2019, 7 for HAM10000).",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=224,
        help="Input spatial resolution (images resized to image_size x image_size).",
    )
    parser.add_argument(
        "--noise_type",
        type=str,
        default="structured",
        choices=["none", "symmetric", "structured", "pairflip"],
        help="Synthetic label noise type injected into training labels.",
    )
    parser.add_argument(
        "--noise_rate",
        type=float,
        default=0.3,
        help="Synthetic label corruption rate in [0.0, 1.0).",
    )
    parser.add_argument(
        "--no_qwk",
        action="store_true",
        help="Disable Quadratic Weighted Kappa reporting (recommended for non-ordinal datasets like HAM10000).",
    )

    # Model & ablation settings
    parser.add_argument(
        "--mode",
        type=str,
        default="dual",
        choices=["dual", "only_cnn", "only_contrastive", "both_cnns"],
        help="Training/relabeling branch configuration (supports Table 5 ablations).",
    )
    parser.add_argument(
        "--cleanlab_backbone",
        type=str,
        default="efficientnet_b5",
        choices=SUPPORTED_BACKBONES,
        help="Backbone for Stage 1 CleanLab K-fold pristine sample identification.",
    )
    parser.add_argument(
        "--contrastive_backbone",
        type=str,
        default="efficientnet_b5",
        choices=SUPPORTED_BACKBONES,
        help="Backbone for the contrastive branch (or first CNN in both_cnns mode).",
    )
    parser.add_argument(
        "--cnn_backbone",
        type=str,
        default="resnet152",
        choices=SUPPORTED_BACKBONES,
        help="Backbone for the discriminative CNN branch.",
    )
    parser.add_argument(
        "--no_pretrained",
        action="store_true",
        help="Initialize backbones from scratch instead of ImageNet weights.",
    )

    # Training hyperparameters
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Computation device (falls back to cpu if CUDA is unavailable).",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed (paper uses 7).")
    parser.add_argument("--batch_size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument(
        "--cleanlab_batch_size",
        type=int,
        default=None,
        help="Batch size for CleanLab K-fold stage (defaults to --batch_size).",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of DataLoader worker processes.",
    )
    parser.add_argument("--lr", type=float, default=1e-4, help="Adam learning rate.")
    parser.add_argument("--k_folds", type=int, default=3, help="K-fold splits for CleanLab.")
    parser.add_argument(
        "--cleanlab_epochs",
        type=int,
        default=3,
        help="Early-stopping epochs per CleanLab fold.",
    )
    parser.add_argument(
        "--n_epochs",
        type=int,
        default=30,
        help="Initial epochs in Round 1 (30 for APTOS 2019, 50 for HAM10000).",
    )
    parser.add_argument(
        "--contrastive_rounds",
        type=int,
        default=10,
        help="Number of iterative training and relabeling rounds.",
    )
    parser.add_argument(
        "--confidence_threshold",
        type=float,
        default=0.9,
        help="Minimum average softmax confidence required for agreement relabeling.",
    )
    parser.add_argument(
        "--mixup_alpha",
        type=float,
        default=0.25,
        help="Beta(alpha, alpha) parameter for Mixup (set 0.0 for No MixUp ablation).",
    )
    parser.add_argument(
        "--lambda_ce",
        type=float,
        default=0.5,
        help="Cross-entropy weight in contrastive branch loss: (1 - lambda_ce)*SupCon + lambda_ce*CE.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.07,
        help="Temperature parameter tau for Supervised Contrastive Loss.",
    )
    parser.add_argument(
        "--no_annealing",
        action="store_true",
        help="Disable 10% per-round epoch annealing (Table 5 No Annealing ablation).",
    )
    parser.add_argument(
        "--no_retraining",
        action="store_true",
        help="Skip final weight-reset retraining on the expanded confident set (Table 5 No Retraining ablation).",
    )
    parser.add_argument(
        "--retrain_epochs",
        type=int,
        default=None,
        help="Epochs for final from-scratch retraining (defaults to --n_epochs).",
    )
    parser.add_argument(
        "--no_save_checkpoint",
        action="store_true",
        help="Do not save final model weights to disk.",
    )

    return parser.parse_args(argv)


def train_cnn_epochs(
    cnn_model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    num_epochs: int,
    label: str = "CNN",
) -> float:
    """Train a discriminative CNN classifier for `num_epochs`."""
    cnn_model.train()
    avg_loss = 0.0
    for epoch in range(num_epochs):
        total_loss = 0.0
        for images, labels in tqdm(
            dataloader, desc=f"{label} Training (Epoch {epoch + 1}/{num_epochs})"
        ):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = cnn_model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / max(1, len(dataloader))
        print(f"{label} Epoch {epoch + 1}/{num_epochs} - Loss: {avg_loss:.4f}")
    return avg_loss


def train_contrastive_epochs(
    model: ContrastiveWrapper,
    dataloader: DataLoader,
    contrastive_criterion: nn.Module,
    ce_criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epochs: int,
    mixup_alpha: float = 0.25,
    lambda_ce: float = 0.5,
) -> float:
    """Train the contrastive branch with Mixup, SupConLoss, and Cross-Entropy."""
    model.train()
    avg_loss = 0.0
    for epoch in range(epochs):
        total_loss = 0.0
        for images, labels in tqdm(
            dataloader, desc=f"Contrastive Training (Epoch {epoch + 1}/{epochs})"
        ):
            images, labels = images.to(device), labels.to(device)
            mixed_images, targets_a, targets_b, lam = mixup_data(
                images, labels, alpha=mixup_alpha
            )
            optimizer.zero_grad()

            # Preserve exact feature normalization behavior from the reference implementation
            features = model.encoder(mixed_images)
            logits = model.linear(features)

            supcon_loss = (
                lam * contrastive_criterion(features, targets_a)
                + (1.0 - lam) * contrastive_criterion(features, targets_b)
            )
            ce_loss = (
                lam * ce_criterion(logits, targets_a)
                + (1.0 - lam) * ce_criterion(logits, targets_b)
            )

            loss = (1.0 - lambda_ce) * supcon_loss + lambda_ce * ce_loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / max(1, len(dataloader))
        print(f"Epoch {epoch + 1}/{epochs} | Avg Loss: {avg_loss:.4f}")
    return avg_loss


@torch.no_grad()
def _forward_relabel_probs(model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """Compute softmax probabilities used during relabeling."""
    if isinstance(model, ContrastiveWrapper):
        features = model.encoder(inputs)
        logits = model.linear(features)
    else:
        logits = model(inputs)
    return torch.softmax(logits, dim=1)


@torch.no_grad()
def relabel_non_confident_samples(
    model1: Optional[nn.Module],
    model2: Optional[nn.Module],
    dataset: RelabelableDataset,
    non_confident_idx: Sequence[int],
    mode: str,
    round_idx: int,
    threshold: float,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    log_csv_path: str,
) -> List[int]:
    """Conservatively relabel non-confident samples and return newly accepted indices.

    Only evaluates samples currently outside the confident pool (`non_confident_idx`),
    protecting already-confident samples from overwriting and enabling progressive
    expansion of the confident subset across rounds.
    """
    if len(non_confident_idx) == 0:
        print("No non-confident samples remain to relabel.")
        return []

    if model1 is not None:
        model1.eval()
    if model2 is not None:
        model2.eval()

    pool_subset = Subset(dataset, list(non_confident_idx))
    loader = DataLoader(
        pool_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    newly_confident: List[int] = []
    changed_count = 0
    confirmed_count = 0
    offset = 0

    with open(log_csv_path, mode="a", newline="") as file:
        writer = csv.writer(file)

        for inputs, _ in loader:
            inputs = inputs.to(device)
            bs = inputs.size(0)

            if mode in ("dual", "both_cnns"):
                assert model1 is not None and model2 is not None
                probs1 = _forward_relabel_probs(model1, inputs)
                probs2 = _forward_relabel_probs(model2, inputs)
                confs1, preds1 = torch.max(probs1, dim=1)
                confs2, preds2 = torch.max(probs2, dim=1)

                for i in range(bs):
                    sample_idx = int(non_confident_idx[offset + i])
                    if preds1[i].item() == preds2[i].item():
                        confidence = 0.5 * (confs1[i].item() + confs2[i].item())
                        predicted_label = int(preds1[i].item())
                        current_label = dataset.get_label(sample_idx)
                        if confidence > threshold:
                            status = (
                                "relabeled"
                                if predicted_label != current_label
                                else "confirmed"
                            )
                            dataset.relabel(sample_idx, predicted_label)
                            newly_confident.append(sample_idx)
                            if status == "relabeled":
                                changed_count += 1
                            else:
                                confirmed_count += 1
                        else:
                            status = "below_threshold"
                        writer.writerow(
                            [
                                round_idx,
                                sample_idx,
                                current_label,
                                predicted_label,
                                f"{confidence:.6f}",
                                status,
                            ]
                        )
            else:
                active_model = model1 if mode == "only_contrastive" else model2
                assert active_model is not None
                probs = _forward_relabel_probs(active_model, inputs)
                confs, preds = torch.max(probs, dim=1)

                for i in range(bs):
                    sample_idx = int(non_confident_idx[offset + i])
                    confidence = float(confs[i].item())
                    predicted_label = int(preds[i].item())
                    current_label = dataset.get_label(sample_idx)
                    if confidence > threshold:
                        status = (
                            "relabeled"
                            if predicted_label != current_label
                            else "confirmed"
                        )
                        dataset.relabel(sample_idx, predicted_label)
                        newly_confident.append(sample_idx)
                        if status == "relabeled":
                            changed_count += 1
                        else:
                            confirmed_count += 1
                    else:
                        status = "below_threshold"
                    writer.writerow(
                        [
                            round_idx,
                            sample_idx,
                            current_label,
                            predicted_label,
                            f"{confidence:.6f}",
                            status,
                        ]
                    )

            offset += bs

    print(
        f"Round {round_idx}: Added {len(newly_confident)} sample(s) to confident pool "
        f"({changed_count} relabeled, {confirmed_count} confirmed)."
    )
    return newly_confident


@torch.no_grad()
def predict_probabilities(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run evaluation on `dataloader` and return (softmax_probs, targets)."""
    model.eval()
    all_probs: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    for x, y in dataloader:
        x = x.to(device)
        if isinstance(model, ContrastiveWrapper):
            # Preserve exact evaluation behavior from reference implementation
            features = model(x)
            logits = model.linear(features)
        else:
            logits = model(x)
        probs = torch.softmax(logits, dim=1)
        all_probs.append(probs.cpu().numpy())
        all_targets.append(y.numpy())

    return np.concatenate(all_probs, axis=0), np.concatenate(all_targets, axis=0)


def compute_metrics(
    targets: np.ndarray,
    preds: np.ndarray,
    compute_qwk: bool = True,
) -> Dict[str, float]:
    """Compute Accuracy, Macro-F1, and optional Quadratic Weighted Kappa."""
    metrics = {
        "macro_f1": float(f1_score(targets, preds, average="macro")),
        "accuracy": float(accuracy_score(targets, preds)),
    }
    if compute_qwk:
        metrics["qwk"] = float(cohen_kappa_score(targets, preds, weights="quadratic"))
    return metrics


def format_metrics(tag: str, metrics: Dict[str, float]) -> str:
    if "qwk" in metrics:
        return (
            f"[{tag}] F1 Score: {metrics['macro_f1']:.4f}, "
            f"Quadratic Weighted Kappa: {metrics['qwk']:.4f}, "
            f"Accuracy: {metrics['accuracy']:.4f}"
        )
    return (
        f"[{tag}] F1 Score: {metrics['macro_f1']:.4f}, "
        f"Accuracy: {metrics['accuracy']:.4f}"
    )


def identify_pristine_samples(
    train_dataset: MedicalImageDataset,
    args: argparse.Namespace,
    device: torch.device,
    cache_path: str,
) -> List[int]:
    """Stage 1: Identify initial confident (pristine) samples via K-fold CleanLab."""
    if os.path.isfile(cache_path):
        print(f"Loading CleanLab confident indices from '{cache_path}'...")
        with open(cache_path, "rb") as f:
            confident_idx = [int(i) for i in pickle.load(f)["confident_idx"]]
        return sorted(confident_idx)

    print(
        f"Running Stage 1 CleanLab ({args.k_folds}-fold CV, "
        f"{args.cleanlab_epochs} epochs/fold, backbone={args.cleanlab_backbone})..."
    )
    kf = KFold(n_splits=args.k_folds, shuffle=True, random_state=args.seed)
    all_probs = torch.zeros((len(train_dataset), args.num_classes), dtype=torch.float32)
    cleanlab_bs = args.cleanlab_batch_size or args.batch_size

    for fold, (train_idx, val_idx) in enumerate(kf.split(range(len(train_dataset)))):
        print(f"CleanLab Fold {fold + 1}/{args.k_folds}")
        train_subset = Subset(train_dataset, train_idx)
        val_subset = Subset(train_dataset, val_idx)
        train_loader = DataLoader(
            train_subset,
            batch_size=cleanlab_bs,
            shuffle=True,
            drop_last=len(train_subset) > cleanlab_bs,
            num_workers=args.num_workers,
        )
        val_loader = DataLoader(
            val_subset,
            batch_size=cleanlab_bs,
            shuffle=False,
            num_workers=args.num_workers,
        )

        model = get_cleanlab_model(
            num_classes=args.num_classes,
            backbone=args.cleanlab_backbone,
            pretrained=not args.no_pretrained,
            dropout=0.4,
            device=device,
        )
        optimizer = optim.Adam(model.parameters(), lr=args.lr)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(args.cleanlab_epochs):
            model.train()
            for x, y in tqdm(
                train_loader, desc=f"Train Fold {fold + 1} Epoch {epoch + 1}"
            ):
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                out = model(x)
                loss = criterion(out, y)
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            offset = 0
            for x, _ in tqdm(val_loader, desc=f"Val Fold {fold + 1}"):
                x = x.to(device)
                probs = torch.softmax(model(x), dim=1).cpu()
                bs = x.size(0)
                all_probs[val_idx[offset : offset + bs]] = probs
                offset += bs

    # Read labels directly without decoding images from disk
    labels_np = np.asarray(train_dataset.labels, dtype=np.int64)
    probs_np = all_probs.numpy()
    ranked_issues = find_label_issues(
        labels_np, probs_np, return_indices_ranked_by="self_confidence"
    )
    confident_idx = sorted(set(range(len(train_dataset))) - set(map(int, ranked_issues)))
    print(f"Confident samples: {len(confident_idx)} / {len(train_dataset)}")

    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump({"confident_idx": confident_idx}, f)

    return confident_idx


def build_branch_models(
    args: argparse.Namespace, device: torch.device
) -> Tuple[
    Optional[nn.Module],
    Optional[nn.Module],
    Optional[optim.Optimizer],
    Optional[optim.Optimizer],
]:
    """Instantiate branch model(s) and their optimizers without duplicate parameters."""
    pretrained = not args.no_pretrained
    model1: Optional[nn.Module] = None
    model2: Optional[nn.Module] = None
    opt1: Optional[optim.Optimizer] = None
    opt2: Optional[optim.Optimizer] = None

    if args.mode in ("dual", "only_contrastive"):
        model1 = get_contrastive_model(
            num_classes=args.num_classes,
            backbone=args.contrastive_backbone,
            pretrained=pretrained,
            device=device,
        )
        # ContrastiveWrapper.parameters() already includes self.linear.parameters()
        opt1 = optim.Adam(model1.parameters(), lr=args.lr)
    elif args.mode == "both_cnns":
        model1 = get_cnn_model(
            num_classes=args.num_classes,
            backbone=args.contrastive_backbone,
            pretrained=pretrained,
            dropout=0.4,
            device=device,
        )
        opt1 = optim.Adam(model1.parameters(), lr=args.lr)

    if args.mode in ("dual", "only_cnn", "both_cnns"):
        model2 = get_cnn_model(
            num_classes=args.num_classes,
            backbone=args.cnn_backbone,
            pretrained=pretrained,
            dropout=0.0,
            device=device,
        )
        opt2 = optim.Adam(model2.parameters(), lr=args.lr)

    return model1, model2, opt1, opt2


def main(args: argparse.Namespace) -> Dict[str, float]:
    if args.data_dir == "/path/to/dataset" or not os.path.isdir(
        os.path.expanduser(args.data_dir)
    ):
        raise FileNotFoundError(
            f"Dataset directory '{args.data_dir}' does not exist. "
            "Pass your dataset path via --data_dir /path/to/your/dataset."
        )

    set_seed(args.seed)
    device = torch.device(
        args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    )
    print(f"Using device: {device} | Mode: {args.mode} | Seed: {args.seed}")

    os.makedirs(args.output_dir, exist_ok=True)
    train_csv = args.train_csv or os.path.join(args.data_dir, "train.csv")
    test_csv = args.test_csv or os.path.join(args.data_dir, "test.csv")
    transform = build_transforms(args.image_size)

    noisy_labels_path = os.path.join(
        args.output_dir, f"noisy_labels_{args.noise_type}_{args.noise_rate}.csv"
    )

    train_dataset = MedicalImageDataset(
        root=args.data_dir,
        csv_file=train_csv,
        train=True,
        images_dir=args.images_dir,
        image_col=args.image_col,
        label_col=args.label_col,
        transform=transform,
        noise_type=args.noise_type,
        noise_rate=args.noise_rate,
        random_state=args.seed,
        nb_classes=args.num_classes,
        save_noisy_labels_path=noisy_labels_path,
    )

    test_dataset = MedicalImageDataset(
        root=args.data_dir,
        csv_file=test_csv,
        train=False,
        images_dir=args.images_dir,
        image_col=args.image_col,
        label_col=args.label_col,
        label_map=train_dataset.label_map,
        transform=transform,
        nb_classes=args.num_classes,
    )

    val_dataset: Optional[MedicalImageDataset] = None
    if args.val_csv is not None:
        val_dataset = MedicalImageDataset(
            root=args.data_dir,
            csv_file=args.val_csv,
            train=False,
            val=True,
            images_dir=args.images_dir,
            image_col=args.image_col,
            label_col=args.label_col,
            label_map=train_dataset.label_map,
            transform=transform,
            nb_classes=args.num_classes,
        )

    log_csv_path = os.path.join(
        args.output_dir, f"confidence_logs_{args.noise_type}_{args.noise_rate}.csv"
    )
    with open(log_csv_path, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "Round",
                "SampleIndex",
                "OriginalLabel",
                "PredictedLabel",
                "Confidence",
                "Status",
            ]
        )

    cache_path = args.cleanlab_cache_path or os.path.join(
        args.output_dir,
        f"cleanlab_outputs_{args.noise_type}_{args.noise_rate}_seed{args.seed}.pkl",
    )

    # Stage 1: CleanLab Pristine Sample Identification
    confident_idx = identify_pristine_samples(train_dataset, args, device, cache_path)
    confident_set = set(confident_idx)
    non_confident_idx = sorted(set(range(len(train_dataset))) - confident_set)

    label_counts = Counter(train_dataset.labels[idx] for idx in confident_idx)
    print("\nInitial confident sample distribution:")
    for cls_id, count in sorted(label_counts.items()):
        print(f"  Class {cls_id}: {count} samples")

    confident_csv_path = os.path.join(
        args.output_dir, f"confident_samples_{args.noise_type}_{args.noise_rate}.csv"
    )
    with open(confident_csv_path, mode="w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Index", "Label"])
        for idx in confident_idx:
            writer.writerow([idx, train_dataset.labels[idx]])

    relabelable_dataset = RelabelableDataset(train_dataset)
    confident_subset = Subset(relabelable_dataset, sorted(confident_set))
    confident_loader = DataLoader(
        confident_subset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=len(confident_subset) > args.batch_size,
        num_workers=args.num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    eval_loader = (
        DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        if val_dataset is not None
        else test_loader
    )
    eval_split_name = "Val" if val_dataset is not None else "Test"

    # Stage 2 & 3: Iterative Dual-Model Training, Relabeling & Annealing
    model1, model2, opt1, opt2 = build_branch_models(args, device)
    contrastive_criterion = SupConLoss(temperature=args.temperature)
    ce_criterion = nn.CrossEntropyLoss()

    epoch_schedule = compute_epoch_schedule(
        initial_epochs=args.n_epochs,
        num_rounds=args.contrastive_rounds,
        anneal=not args.no_annealing,
    )
    compute_qwk = not args.no_qwk

    for r in range(args.contrastive_rounds):
        round_num = r + 1
        current_epochs = epoch_schedule[r]
        print(
            f"\n--- Contrastive Round {round_num}/{args.contrastive_rounds} "
            f"(epochs={current_epochs}, confident={len(confident_set)}/{len(train_dataset)}) ---"
        )

        if model1 is not None and opt1 is not None:
            if isinstance(model1, ContrastiveWrapper):
                loss1 = train_contrastive_epochs(
                    model=model1,
                    dataloader=confident_loader,
                    contrastive_criterion=contrastive_criterion,
                    ce_criterion=ce_criterion,
                    optimizer=opt1,
                    device=device,
                    epochs=current_epochs,
                    mixup_alpha=args.mixup_alpha,
                    lambda_ce=args.lambda_ce,
                )
                print(f"Contrastive Model Loss: {loss1:.4f}")
            else:
                train_cnn_epochs(
                    cnn_model=model1,
                    dataloader=confident_loader,
                    optimizer=opt1,
                    criterion=ce_criterion,
                    device=device,
                    num_epochs=current_epochs,
                    label="CNN-1",
                )

        if model2 is not None and opt2 is not None:
            train_cnn_epochs(
                cnn_model=model2,
                dataloader=confident_loader,
                optimizer=opt2,
                criterion=ce_criterion,
                device=device,
                num_epochs=current_epochs,
                label="ResNet",
            )

        # Conservative agreement-based relabeling on non-confident pool + confident set expansion
        newly_confident = relabel_non_confident_samples(
            model1=model1,
            model2=model2,
            dataset=relabelable_dataset,
            non_confident_idx=non_confident_idx,
            mode=args.mode,
            round_idx=round_num,
            threshold=args.confidence_threshold,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            log_csv_path=log_csv_path,
        )

        if newly_confident:
            confident_set.update(newly_confident)
            non_confident_idx = sorted(set(range(len(train_dataset))) - confident_set)

        confident_subset = Subset(relabelable_dataset, sorted(confident_set))
        confident_loader = DataLoader(
            confident_subset,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=len(confident_subset) > args.batch_size,
            num_workers=args.num_workers,
        )
        print(
            f"Updated confident pool: {len(confident_set)} / {len(train_dataset)} "
            f"({100.0 * len(confident_set) / len(train_dataset):.1f}%)"
        )

        # Round-level monitoring (uses val_loader when --val_csv is provided, else test_loader)
        if model1 is not None:
            p1, targets = predict_probabilities(model1, eval_loader, device)
            m1 = compute_metrics(targets, np.argmax(p1, axis=1), compute_qwk=compute_qwk)
            print(format_metrics(f"Round {round_num} ({eval_split_name}) - Branch 1", m1))

        if model2 is not None:
            p2, targets = predict_probabilities(model2, eval_loader, device)
            m2 = compute_metrics(targets, np.argmax(p2, axis=1), compute_qwk=compute_qwk)
            print(format_metrics(f"Round {round_num} ({eval_split_name}) - Branch 2", m2))

    # Final From-Scratch Retraining on the largest available confident dataset (Paper Sec. 3.3)
    if not args.no_retraining:
        retrain_epochs = args.retrain_epochs or args.n_epochs
        print(
            f"\n--- Final Retraining from Reset Weights "
            f"(epochs={retrain_epochs}, confident={len(confident_set)}/{len(train_dataset)}) ---"
        )
        model1, model2, opt1, opt2 = build_branch_models(args, device)

        if model1 is not None and opt1 is not None:
            if isinstance(model1, ContrastiveWrapper):
                loss1 = train_contrastive_epochs(
                    model=model1,
                    dataloader=confident_loader,
                    contrastive_criterion=contrastive_criterion,
                    ce_criterion=ce_criterion,
                    optimizer=opt1,
                    device=device,
                    epochs=retrain_epochs,
                    mixup_alpha=args.mixup_alpha,
                    lambda_ce=args.lambda_ce,
                )
                print(f"Final Contrastive Model Loss: {loss1:.4f}")
            else:
                train_cnn_epochs(
                    cnn_model=model1,
                    dataloader=confident_loader,
                    optimizer=opt1,
                    criterion=ce_criterion,
                    device=device,
                    num_epochs=retrain_epochs,
                    label="Final CNN-1",
                )

        if model2 is not None and opt2 is not None:
            train_cnn_epochs(
                cnn_model=model2,
                dataloader=confident_loader,
                optimizer=opt2,
                criterion=ce_criterion,
                device=device,
                num_epochs=retrain_epochs,
                label="Final ResNet",
            )

    # Stage 4: Late-Fusion Inference (Eq. 5: p_final = 0.5 * (p_CNN + p_CL))
    if model1 is not None and model2 is not None:
        probs1, targets = predict_probabilities(model1, test_loader, device)
        probs2, _ = predict_probabilities(model2, test_loader, device)
        final_probs = 0.5 * (probs1 + probs2)
    elif model1 is not None:
        final_probs, targets = predict_probabilities(model1, test_loader, device)
    else:
        assert model2 is not None
        final_probs, targets = predict_probabilities(model2, test_loader, device)

    final_preds = np.argmax(final_probs, axis=1)
    final_confs = np.max(final_probs, axis=1)
    final_metrics = compute_metrics(targets, final_preds, compute_qwk=compute_qwk)
    print("\n" + format_metrics("Final Round - Averaged", final_metrics))

    csv_filename = os.path.join(
        args.output_dir,
        f"predictions_{args.noise_type}_rate_{args.noise_rate}_{args.mode}.csv",
    )
    with open(csv_filename, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["SampleIndex", "ImageName", "PredictedLabel", "Confidence"])
        for i, (pred, conf) in enumerate(zip(final_preds, final_confs)):
            writer.writerow([i, test_dataset.image_names[i], int(pred), f"{conf:.6f}"])
    print(f"Predictions saved to '{csv_filename}'")

    if not args.no_save_checkpoint:
        ckpt_dir = os.path.join(args.output_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(
            ckpt_dir,
            f"gradecar_{args.mode}_{args.noise_type}_{args.noise_rate}_seed{args.seed}.pt",
        )
        torch.save(
            {
                "args": vars(args),
                "label_map": train_dataset.label_map,
                "model1_state_dict": model1.state_dict() if model1 is not None else None,
                "model2_state_dict": model2.state_dict() if model2 is not None else None,
                "final_metrics": final_metrics,
                "final_confident_count": len(confident_set),
            },
            ckpt_path,
        )
        print(f"Checkpoint saved to '{ckpt_path}'")

    return final_metrics


if __name__ == "__main__":
    cli_args = parse_args()
    main(cli_args)
