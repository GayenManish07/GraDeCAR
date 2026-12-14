"""Standalone late-fusion inference script for trained GraDeCAR checkpoints."""

import argparse
import csv
import os
from types import SimpleNamespace
from typing import Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from loader import MedicalImageDataset
from main import (
    build_branch_models,
    build_transforms,
    compute_metrics,
    format_metrics,
    predict_probabilities,
)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run late-fusion inference with a trained GraDeCAR checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="/path/to/outputs/checkpoints/gradecar_dual_structured_0.3_seed7.pt",
        help="Path to the .pt checkpoint saved by main.py.",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/path/to/dataset",
        help="Root directory containing the CSV and images.",
    )
    parser.add_argument(
        "--csv_file",
        type=str,
        default=None,
        help="Path to evaluation/inference CSV (defaults to <data_dir>/test.csv).",
    )
    parser.add_argument(
        "--images_dir",
        type=str,
        default=None,
        help="Optional explicit path to image folder.",
    )
    parser.add_argument(
        "--image_col",
        type=str,
        default=None,
        help="CSV column for image filenames (auto-detected if omitted).",
    )
    parser.add_argument(
        "--label_col",
        type=str,
        default=None,
        help="CSV column for ground-truth labels (ignored if --unlabeled).",
    )
    parser.add_argument(
        "--unlabeled",
        action="store_true",
        help="Run inference on an unlabeled CSV without computing ground-truth metrics.",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="./outputs/inference_predictions.csv",
        help="Destination path for the predicted labels CSV.",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--no_qwk", action="store_true")
    return parser.parse_args(argv)


def main(args: argparse.Namespace) -> None:
    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found: '{args.checkpoint}'. "
            "Pass a valid checkpoint via --checkpoint /path/to/model.pt."
        )

    device = torch.device(
        args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    )
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    train_cfg = SimpleNamespace(**ckpt["args"])
    train_cfg.no_pretrained = True  # weights come from checkpoint

    model1, model2, _, _ = build_branch_models(train_cfg, device)
    if model1 is not None and ckpt.get("model1_state_dict") is not None:
        model1.load_state_dict(ckpt["model1_state_dict"])
    if model2 is not None and ckpt.get("model2_state_dict") is not None:
        model2.load_state_dict(ckpt["model2_state_dict"])

    csv_file = args.csv_file or os.path.join(args.data_dir, "test.csv")
    dataset = MedicalImageDataset(
        root=args.data_dir,
        csv_file=csv_file,
        train=False,
        images_dir=args.images_dir,
        image_col=args.image_col,
        label_col=args.label_col,
        label_map=ckpt.get("label_map"),
        has_labels=not args.unlabeled,
        transform=build_transforms(getattr(train_cfg, "image_size", 224)),
        nb_classes=train_cfg.num_classes,
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    if model1 is not None and model2 is not None:
        probs1, targets = predict_probabilities(model1, loader, device)
        probs2, _ = predict_probabilities(model2, loader, device)
        final_probs = 0.5 * (probs1 + probs2)
    elif model1 is not None:
        final_probs, targets = predict_probabilities(model1, loader, device)
    else:
        assert model2 is not None
        final_probs, targets = predict_probabilities(model2, loader, device)

    preds = np.argmax(final_probs, axis=1)
    confs = np.max(final_probs, axis=1)

    inv_label_map = (
        {v: k for k, v in ckpt["label_map"].items()}
        if ckpt.get("label_map") is not None
        else None
    )

    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    with open(args.output_csv, mode="w", newline="") as f:
        writer = csv.writer(f)
        header = ["SampleIndex", "ImageName", "PredictedLabel", "Confidence"]
        if inv_label_map is not None:
            header.append("PredictedClassName")
        writer.writerow(header)

        for i, (pred, conf) in enumerate(zip(preds, confs)):
            row = [i, dataset.image_names[i], int(pred), f"{conf:.6f}"]
            if inv_label_map is not None:
                row.append(inv_label_map.get(int(pred), str(pred)))
            writer.writerow(row)

    print(f"Saved {len(preds)} predictions to '{args.output_csv}'")

    if not args.unlabeled:
        metrics = compute_metrics(targets, preds, compute_qwk=not args.no_qwk)
        print(format_metrics("Inference Evaluation", metrics))


if __name__ == "__main__":
    main(parse_args())
