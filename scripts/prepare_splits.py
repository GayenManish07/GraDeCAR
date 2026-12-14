"""Create stratified train / val / test CSV splits for APTOS 2019, HAM10000, or custom datasets.

Matches the paper's dataset split conventions:
  - APTOS 2019 (3,662 images): 80% / 10% / 10% stratified (2,929 train / 367 val / 366 test)
  - HAM10000  (10,015 images): 80% / 20% stratified       (8,012 train / 2,003 test)

Example usage:
  # APTOS 2019 (80/10/10)
  python scripts/prepare_splits.py \
      --input_csv /path/to/aptos_raw/train.csv \
      --output_dir /path/to/aptos_2019 \
      --train_ratio 0.8 --val_ratio 0.1 --test_ratio 0.1 --seed 7

  # HAM10000 (80/20)
  python scripts/prepare_splits.py \
      --input_csv /path/to/ham10000_raw/HAM10000_metadata.csv \
      --output_dir /path/to/ham10000 \
      --train_ratio 0.8 --val_ratio 0.0 --test_ratio 0.2 --seed 7
"""

import argparse
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

DEFAULT_LABEL_CANDIDATES = ("diagnosis", "dx", "label", "class", "target")


def infer_label_col(df: pd.DataFrame, label_col: Optional[str] = None) -> str:
    if label_col is not None:
        if label_col not in df.columns:
            raise ValueError(f"Column '{label_col}' not found in CSV columns: {list(df.columns)}")
        return label_col
    for cand in DEFAULT_LABEL_CANDIDATES:
        if cand in df.columns:
            return cand
    if len(df.columns) < 2:
        raise ValueError(f"Expected at least 2 columns in CSV; got {list(df.columns)}")
    return str(df.columns[1])


def _apportion_counts(
    class_counts: np.ndarray, target_total: int, rng: np.random.RandomState
) -> np.ndarray:
    """Apportion `target_total` items proportionally across classes (largest-remainder method)."""
    total = int(class_counts.sum())
    if target_total <= 0 or total == 0:
        return np.zeros_like(class_counts)
    if target_total >= total:
        return class_counts.copy()

    exact = class_counts * (target_total / float(total))
    alloc = np.minimum(np.floor(exact).astype(np.int64), class_counts)
    remainder = int(target_total - alloc.sum())
    if remainder > 0:
        frac = exact - alloc
        eligible = np.where(alloc < class_counts)[0]
        tie_breaker = rng.random(len(eligible))
        order = eligible[np.lexsort((tie_breaker, -frac[eligible]))]
        alloc[order[:remainder]] += 1
    return alloc


def stratified_split_indices(
    labels: Sequence,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 7,
) -> Tuple[List[int], List[int], List[int]]:
    """Return stratified (train_idx, val_idx, test_idx) index lists.

    Matches two-stage scikit-learn `train_test_split(..., stratify=y)` sizing:
    first reserving `ceil(N * (val_ratio + test_ratio))` holdout samples, then
    splitting the holdout into `val` and `test` via largest-remainder stratification.
    """
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(
            f"Split ratios must sum to 1.0 (got {train_ratio} + {val_ratio} + {test_ratio} = {total})."
        )
    if train_ratio <= 0 or test_ratio <= 0 or val_ratio < 0:
        raise ValueError("train_ratio and test_ratio must be > 0, and val_ratio must be >= 0.")

    rng = np.random.RandomState(seed)
    by_class: Dict[object, List[int]] = {}
    for idx, lbl in enumerate(labels):
        by_class.setdefault(lbl, []).append(idx)

    cls_keys = sorted(by_class.keys(), key=str)
    cls_arrays = []
    for cls_key in cls_keys:
        arr = np.array(by_class[cls_key], dtype=np.int64)
        rng.shuffle(arr)
        cls_arrays.append(arr)

    counts = np.array([len(arr) for arr in cls_arrays], dtype=np.int64)
    n_total = int(counts.sum())

    n_holdout = int(np.ceil(round(n_total * (val_ratio + test_ratio), 9)))
    n_train = n_total - n_holdout
    train_alloc = _apportion_counts(counts, n_train, rng)

    holdout_counts = counts - train_alloc
    if val_ratio > 0.0:
        val_frac = val_ratio / (val_ratio + test_ratio)
        n_val = int(np.ceil(round(n_holdout * val_frac, 9)))
        val_alloc = _apportion_counts(holdout_counts, n_val, rng)
    else:
        val_alloc = np.zeros_like(holdout_counts)

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    for arr, k_tr, k_va in zip(cls_arrays, train_alloc, val_alloc):
        k_tr_i = int(k_tr)
        k_va_i = int(k_va)
        train_idx.extend(arr[:k_tr_i].tolist())
        val_idx.extend(arr[k_tr_i : k_tr_i + k_va_i].tolist())
        test_idx.extend(arr[k_tr_i + k_va_i :].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)
    return train_idx, val_idx, test_idx


def create_splits(
    input_csv: str,
    output_dir: str,
    label_col: Optional[str] = None,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 7,
) -> Dict[str, int]:
    """Read `input_csv` and write stratified train.csv, optional val.csv, and test.csv."""
    if not os.path.isfile(input_csv):
        raise FileNotFoundError(f"Input CSV not found: '{input_csv}'")

    df = pd.read_csv(input_csv)
    resolved_lbl = infer_label_col(df, label_col=label_col)

    train_idx, val_idx, test_idx = stratified_split_indices(
        df[resolved_lbl].tolist(),
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    os.makedirs(output_dir, exist_ok=True)
    df.iloc[train_idx].to_csv(os.path.join(output_dir, "train.csv"), index=False)
    df.iloc[test_idx].to_csv(os.path.join(output_dir, "test.csv"), index=False)
    counts = {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)}

    if len(val_idx) > 0:
        df.iloc[val_idx].to_csv(os.path.join(output_dir, "val.csv"), index=False)

    print(
        f"Created stratified splits in '{output_dir}' using label column '{resolved_lbl}': "
        f"train={counts['train']}, val={counts['val']}, test={counts['test']}"
    )
    return counts


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create stratified train/val/test CSV splits for GraDeCAR datasets."
    )
    parser.add_argument(
        "--input_csv",
        type=str,
        default="/path/to/raw_dataset/train.csv",
        help="Path to the full labeled CSV (e.g., Kaggle APTOS train.csv or HAM10000_metadata.csv).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/path/to/dataset_split",
        help="Directory where train.csv, (optional) val.csv, and test.csv will be written.",
    )
    parser.add_argument(
        "--label_col",
        type=str,
        default=None,
        help="Column name for stratification labels (auto-detected if omitted).",
    )
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args(argv)


if __name__ == "__main__":
    cli_args = parse_args()
    create_splits(
        input_csv=cli_args.input_csv,
        output_dir=cli_args.output_dir,
        label_col=cli_args.label_col,
        train_ratio=cli_args.train_ratio,
        val_ratio=cli_args.val_ratio,
        test_ratio=cli_args.test_ratio,
        seed=cli_args.seed,
    )

