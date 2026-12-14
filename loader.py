"""Dataset loader and relabelable wrapper for GraDeCAR.

Supports APTOS 2019, HAM10000, and arbitrary CSV-indexed medical image
classification datasets under both split-folder (`root/train`, `root/test`)
and flat-folder (`root/images`) layouts.
"""

import csv
import os
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, Subset

from noise import (
    inject_label_noise,
    multiclass_noisify,
    noisify_pairflip,
    noisify_structured,
    noisify_symmetric,
)

SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
DEFAULT_COL_PAIRS = (
    ("id_code", "diagnosis"),   # APTOS 2019
    ("image_id", "dx"),         # HAM10000
    ("image", "label"),
    ("filename", "label"),
    ("image_name", "label"),
)


HAM10000_PART_DIRS = ("HAM10000_images_part_1", "HAM10000_images_part_2")


def resolve_images_dirs(root: str, split: str, images_dir: Optional[str] = None) -> List[str]:
    """Resolve one or more image directories (split subfolder, flat images/, or HAM10000 parts)."""
    if images_dir is not None:
        return [os.path.expanduser(images_dir)]

    for candidate in (os.path.join(root, split), os.path.join(root, "images")):
        if os.path.isdir(candidate):
            return [candidate]

    ham_parts = [
        os.path.join(root, d) for d in HAM10000_PART_DIRS if os.path.isdir(os.path.join(root, d))
    ]
    if ham_parts:
        return ham_parts

    if os.path.isdir(root):
        return [root]
    return [os.path.join(root, split)]


def resolve_images_dir(root: str, split: str, images_dir: Optional[str] = None) -> str:
    """Resolve the primary image directory from explicit path, split subfolder, or flat images/."""
    return resolve_images_dirs(root, split, images_dir=images_dir)[0]


def resolve_csv_columns(
    df: pd.DataFrame,
    image_col: Optional[str] = None,
    label_col: Optional[str] = None,
    has_labels: bool = True,
) -> Tuple[str, Optional[str]]:
    """Resolve CSV column names for image filenames and (optional) class labels."""
    cols = list(df.columns)
    if not cols:
        raise ValueError("CSV file has no columns.")

    if image_col is not None:
        if image_col not in df.columns:
            raise ValueError(f"Column '{image_col}' not found in CSV columns: {cols}")
        resolved_img = image_col
    else:
        resolved_img = None
        for img_cand, _ in DEFAULT_COL_PAIRS:
            if img_cand in df.columns:
                resolved_img = img_cand
                break
        if resolved_img is None:
            resolved_img = cols[0]

    if not has_labels:
        return resolved_img, None

    if label_col is not None:
        if label_col not in df.columns:
            raise ValueError(f"Column '{label_col}' not found in CSV columns: {cols}")
        resolved_lbl = label_col
    else:
        resolved_lbl = None
        for _, lbl_cand in DEFAULT_COL_PAIRS:
            if lbl_cand in df.columns and lbl_cand != resolved_img:
                resolved_lbl = lbl_cand
                break
        if resolved_lbl is None:
            if len(cols) < 2:
                raise ValueError(
                    f"CSV must contain at least 2 columns for labeled mode; got {cols}."
                )
            resolved_lbl = cols[1] if cols[0] == resolved_img else cols[0]

    return resolved_img, resolved_lbl


def resolve_image_path(
    data_dir: Union[str, Sequence[str]], raw_name: str
) -> Optional[str]:
    """Find an image file across one or more directories, trying common extensions if omitted."""
    search_dirs = [data_dir] if isinstance(data_dir, str) else list(data_dir)
    name = str(raw_name).strip()
    _, ext = os.path.splitext(name)
    try_exts = ext.lower() not in SUPPORTED_EXTENSIONS

    for directory in search_dirs:
        direct_path = os.path.join(directory, name)
        if os.path.isfile(direct_path):
            return direct_path

        if try_exts:
            for cand_ext in SUPPORTED_EXTENSIONS + tuple(
                e.upper() for e in SUPPORTED_EXTENSIONS
            ):
                cand_path = os.path.join(directory, name + cand_ext)
                if os.path.isfile(cand_path):
                    return cand_path

    return None


class MedicalImageDataset(Dataset):
    """Generic CSV-backed medical image dataset with optional synthetic label noise.

    Backward-compatible with the original `APTOS` loader interface while also
    supporting HAM10000 and arbitrary custom datasets.
    """

    def __init__(
        self,
        root: str,
        csv_file: str,
        train: bool = True,
        val: bool = False,
        split: Optional[str] = None,
        images_dir: Optional[str] = None,
        image_col: Optional[str] = None,
        label_col: Optional[str] = None,
        label_map: Optional[Dict[str, int]] = None,
        has_labels: bool = True,
        transform=None,
        noise_type: Optional[str] = None,
        noise_rate: float = 0.0,
        random_state: int = 7,
        nb_classes: Optional[int] = None,
        save_noisy_labels_path: Optional[str] = None,
    ):
        self.root = os.path.expanduser(root)
        self.csv_file = os.path.expanduser(csv_file)
        self.train = train
        self.val = val
        self.split = split or ("train" if train else ("val" if val else "test"))
        self.transform = transform
        self.noise_type = noise_type
        self.noise_rate = float(noise_rate)
        self.random_state = int(random_state)
        self.has_labels = has_labels
        self.data_dirs = resolve_images_dirs(self.root, self.split, images_dir=images_dir)
        self.data_dir = self.data_dirs[0]

        if not os.path.isfile(self.csv_file):
            raise FileNotFoundError(
                f"CSV file not found: '{self.csv_file}'. "
                "Please pass a valid path via --data_dir / --train_csv / --test_csv."
            )

        self.images, raw_labels, self.image_names, self.label_map = self._load_data(
            image_col=image_col,
            label_col=label_col,
            label_map=label_map,
        )

        if len(self.images) == 0:
            searched = ", ".join(f"'{d}'" for d in self.data_dirs)
            raise FileNotFoundError(
                f"No images found in {searched} matching entries in '{self.csv_file}'. "
                "Check your --data_dir / --images_dir layout."
            )

        self.original_labels: List[int] = list(raw_labels)
        self.labels: List[int] = list(raw_labels)

        if self.has_labels:
            inferred_classes = (max(self.labels) + 1) if self.labels else 0
            self.nb_classes = nb_classes if nb_classes is not None else inferred_classes
        else:
            self.nb_classes = nb_classes or 0

        self.actual_noise_rate = 0.0
        self.transition_matrix = (
            np.eye(self.nb_classes, dtype=np.float64) if self.nb_classes > 0 else None
        )

        # Inject synthetic label noise only on labeled training splits
        if (
            self.has_labels
            and self.train
            and self.noise_type is not None
            and str(self.noise_type).lower() != "none"
            and self.noise_rate > 0.0
        ):
            noisy_arr, self.actual_noise_rate, self.transition_matrix = inject_label_noise(
                train_labels=np.asarray(self.original_labels, dtype=np.int64),
                noise_type=self.noise_type,
                noise_rate=self.noise_rate,
                nb_classes=self.nb_classes,
                random_state=self.random_state,
                verbose=True,
            )
            self.labels = noisy_arr.tolist()
            print(f"Noise type: {self.noise_type} | Target rate: {self.noise_rate:.2f} | Actual rate: {self.actual_noise_rate:.2f}")

            if save_noisy_labels_path is not None:
                self.save_labels_to_file(
                    self.original_labels, self.labels, save_noisy_labels_path
                )

            self.noise_or_not = np.asarray(self.labels) == np.asarray(self.original_labels)
        else:
            self.noise_or_not = np.ones(len(self.labels), dtype=bool)

    def _load_data(
        self,
        image_col: Optional[str],
        label_col: Optional[str],
        label_map: Optional[Dict[str, int]],
    ) -> Tuple[List[str], List[int], List[str], Optional[Dict[str, int]]]:
        df = pd.read_csv(self.csv_file)
        resolved_img_col, resolved_lbl_col = resolve_csv_columns(
            df, image_col=image_col, label_col=label_col, has_labels=self.has_labels
        )

        # Build or apply label mapping if labels are strings (e.g., HAM10000 dx codes)
        active_label_map = dict(label_map) if label_map is not None else None
        if self.has_labels and resolved_lbl_col is not None:
            col_series = df[resolved_lbl_col]
            if active_label_map is None and not pd.api.types.is_numeric_dtype(col_series):
                unique_vals = sorted(str(v).strip() for v in col_series.dropna().unique())
                active_label_map = {val: idx for idx, val in enumerate(unique_vals)}

        images: List[str] = []
        labels: List[int] = []
        image_names: List[str] = []
        missing_count = 0

        for _, row in df.iterrows():
            raw_name = row[resolved_img_col]
            img_path = resolve_image_path(self.data_dirs, raw_name)
            if img_path is None:
                missing_count += 1
                continue

            images.append(img_path)
            image_names.append(os.path.basename(img_path))

            if self.has_labels and resolved_lbl_col is not None:
                raw_lbl = row[resolved_lbl_col]
                if active_label_map is not None:
                    lbl_key = str(raw_lbl).strip()
                    if lbl_key not in active_label_map:
                        raise ValueError(
                            f"Unknown label '{lbl_key}' not in label_map {active_label_map}."
                        )
                    labels.append(int(active_label_map[lbl_key]))
                else:
                    labels.append(int(raw_lbl))
            else:
                labels.append(-1)

        if missing_count > 0:
            searched = ", ".join(f"'{d}'" for d in self.data_dirs)
            print(
                f"Warning: {missing_count} image(s) listed in '{self.csv_file}' "
                f"were not found in {searched} and were skipped."
            )

        return images, labels, image_names, active_label_map

    def __getitem__(self, index: int):
        img = Image.open(self.images[index]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[index])

    def __len__(self) -> int:
        return len(self.images)

    def save_labels_to_file(
        self,
        original_labels: Sequence[int],
        noisy_labels: Sequence[int],
        file_path: str,
    ) -> None:
        """Save clean and noisy training labels to a CSV file."""
        parent = os.path.dirname(file_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(file_path, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Image_Name", "Original_Label", "Noisy_Label"])
            for img_name, orig_lbl, noisy_lbl in zip(
                self.image_names, original_labels, noisy_labels
            ):
                writer.writerow([img_name, int(orig_lbl), int(noisy_lbl)])


class RelabelableDataset(Dataset):
    """Dataset wrapper that supports progressive in-memory relabeling.

    Unlike the original wrapper, `get_label(idx)` and `current_labels` reflect
    applied relabels without re-reading image files from disk.
    """

    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self.relabels: Dict[int, int] = {}

    def relabel(self, idx: int, new_label: int) -> None:
        """Assign an updated label to sample `idx`."""
        self.relabels[int(idx)] = int(new_label)

    def get_label(self, idx: int) -> int:
        """Return the current effective label for sample `idx` without loading the image."""
        idx = int(idx)
        if idx in self.relabels:
            return self.relabels[idx]
        return int(self.original_labels[idx])

    @property
    def original_labels(self) -> List[int]:
        """Return the initial (post-noise-injection) labels of the wrapped dataset."""
        if isinstance(self.dataset, Subset):
            base_labels = self.dataset.dataset.labels
            return [int(base_labels[i]) for i in self.dataset.indices]
        return [int(lbl) for lbl in self.dataset.labels]

    @property
    def current_labels(self) -> List[int]:
        """Return all labels with any accepted relabels applied."""
        base = self.original_labels
        return [self.relabels.get(i, base[i]) for i in range(len(base))]

    @property
    def labels(self) -> List[int]:
        """Return current effective labels (reflecting accepted relabels)."""
        return self.current_labels

    def __getitem__(self, idx: int):
        img, base_label = self.dataset[idx]
        label = self.relabels.get(int(idx), int(base_label))
        return img, label

    def __len__(self) -> int:
        return len(self.dataset)


# Backward-compatible alias matching original codebase imports
APTOS = MedicalImageDataset

__all__ = [
    "APTOS",
    "MedicalImageDataset",
    "RelabelableDataset",
    "inject_label_noise",
    "multiclass_noisify",
    "noisify_pairflip",
    "noisify_structured",
    "noisify_symmetric",
    "resolve_csv_columns",
    "resolve_image_path",
    "resolve_images_dir",
    "resolve_images_dirs",
]
