"""Unit tests for GraDeCAR noise injection, log plotting, and dataset utilities."""

import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from noise import (  # noqa: E402
    inject_label_noise,
    multiclass_noisify,
    noisify_pairflip,
    noisify_structured,
    noisify_symmetric,
)
from plot_logs import parse_training_log  # noqa: E402
from scripts.prepare_splits import create_splits, stratified_split_indices  # noqa: E402


class TestNoiseInjection(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(42)
        self.y = rng.randint(0, 5, size=2000)

    def test_symmetric_noise_rate_and_numpy2_compat(self):
        y_noisy, actual, P = noisify_symmetric(self.y, 0.3, nb_classes=5, random_state=7, verbose=False)
        self.assertEqual(y_noisy.shape, self.y.shape)
        self.assertTrue(np.allclose(P.sum(axis=1), 1.0))
        self.assertAlmostEqual(actual, 0.3, delta=0.05)

    def test_zero_noise_no_unbound_local_error(self):
        for fn in (noisify_symmetric, noisify_structured, noisify_pairflip):
            y_noisy, actual, P = fn(self.y, 0.0, nb_classes=5, random_state=7, verbose=False)
            self.assertEqual(actual, 0.0)
            np.testing.assert_array_equal(y_noisy, self.y)
            np.testing.assert_allclose(P, np.eye(5))

    def test_structured_noise_prefers_adjacent_classes(self):
        _, _, P = noisify_structured(self.y, 0.3, nb_classes=5, random_state=7, verbose=False)
        self.assertTrue(np.allclose(P.sum(axis=1), 1.0))
        # For interior class 2, adjacent classes 1 and 3 must exceed distant classes 0 and 4
        self.assertGreater(P[2, 1], P[2, 0])
        self.assertGreater(P[2, 3], P[2, 4])

    def test_pairflip_noise_cyclic(self):
        _, actual, P = noisify_pairflip(self.y, 0.25, nb_classes=5, random_state=7, verbose=False)
        self.assertAlmostEqual(actual, 0.25, delta=0.05)
        self.assertAlmostEqual(P[4, 0], 0.25)

    def test_inject_label_noise_none_passthrough(self):
        y_noisy, actual, P = inject_label_noise(self.y, "none", 0.5, nb_classes=5, verbose=False)
        self.assertEqual(actual, 0.0)
        np.testing.assert_array_equal(y_noisy, self.y)
        np.testing.assert_allclose(P, np.eye(5))

    def test_deterministic_seed(self):
        y1, _, _ = noisify_structured(self.y, 0.4, nb_classes=5, random_state=7, verbose=False)
        y2, _, _ = noisify_structured(self.y, 0.4, nb_classes=5, random_state=7, verbose=False)
        np.testing.assert_array_equal(y1, y2)


class TestLogParser(unittest.TestCase):
    def test_parse_training_log(self):
        sample_log = "\n".join(
            [
                "--- Contrastive Round 1/10 (epochs=30, confident=2000/2929) ---",
                "Epoch 1/30 | Avg Loss: 2.3456",
                "Epoch 2/30 | Avg Loss: 1.9876",
                "ResNet Epoch 1/30 - Loss: 0.8765",
                "Updated confident pool: 2150 / 2929 (73.4%)",
                "--- Contrastive Round 2/10 (epochs=27, confident=2150/2929) ---",
                "Epoch 1/27 | Avg Loss: 1.5432",
                "ResNet Epoch 1/27 - Loss: 0.4321",
                "Updated confident pool: 2300 / 2929 (78.5%)",
            ]
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as tf:
            tf.write(sample_log)
            tmp_path = tf.name
        try:
            rounds, r_con, r_cnn, e_con, e_cnn, pcts = parse_training_log(tmp_path)
            self.assertEqual(rounds, [1, 2])
            self.assertEqual(r_con, [1.9876, 1.5432])
            self.assertEqual(r_cnn, [0.8765, 0.4321])
            self.assertEqual(len(e_con), 3)
            self.assertEqual(len(e_cnn), 2)
            self.assertEqual(pcts, [73.4, 78.5])
        finally:
            os.remove(tmp_path)

    def test_parse_training_log_excludes_final_retraining_from_last_round(self):
        sample_log = "\n".join(
            [
                "--- Contrastive Round 1/2 (epochs=30, confident=2000/2929) ---",
                "Epoch 1/30 | Avg Loss: 2.3456",
                "ResNet Epoch 1/30 - Loss: 0.8765",
                "Updated confident pool: 2150 / 2929 (73.4%)",
                "--- Contrastive Round 2/2 (epochs=27, confident=2150/2929) ---",
                "Epoch 1/27 | Avg Loss: 1.5432",
                "ResNet Epoch 1/27 - Loss: 0.4321",
                "Updated confident pool: 2300 / 2929 (78.5%)",
                "--- Final Retraining from Reset Weights (epochs=30, confident=2300/2929) ---",
                "Epoch 1/30 | Avg Loss: 3.1111",
                "Final ResNet Epoch 1/30 - Loss: 1.2222",
            ]
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as tf:
            tf.write(sample_log)
            tmp_path = tf.name
        try:
            rounds, r_con, r_cnn, e_con, e_cnn, pcts = parse_training_log(tmp_path)
            self.assertEqual(rounds, [1, 2])
            self.assertEqual(r_con, [2.3456, 1.5432])
            self.assertEqual(r_cnn, [0.8765, 0.4321])
            self.assertEqual(e_con, [2.3456, 1.5432])
            self.assertEqual(e_cnn, [0.8765, 0.4321])
            self.assertEqual(pcts, [73.4, 78.5])
        finally:
            os.remove(tmp_path)


class TestPrepareSplits(unittest.TestCase):
    def test_aptos_80_10_10_exact_stratified_counts(self):
        # Table 1 class distribution: total = 3,662 -> 2,929 train / 367 val / 366 test
        labels = [0] * 1805 + [1] * 370 + [2] * 999 + [3] * 193 + [4] * 295
        tr, va, te = stratified_split_indices(labels, 0.8, 0.1, 0.1, seed=7)
        self.assertEqual(len(tr), 2929)
        self.assertEqual(len(va), 367)
        self.assertEqual(len(te), 366)
        self.assertEqual(len(set(tr) | set(va) | set(te)), 3662)

    def test_ham10000_80_20_exact_stratified_counts(self):
        # Table 1 class distribution: total = 10,015 -> 8,012 train / 0 val / 2,003 test
        labels = (
            ["nv"] * 6705
            + ["mel"] * 1113
            + ["bkl"] * 1099
            + ["bcc"] * 514
            + ["akiec"] * 327
            + ["vasc"] * 142
            + ["df"] * 115
        )
        tr, va, te = stratified_split_indices(labels, 0.8, 0.0, 0.2, seed=7)
        self.assertEqual(len(tr), 8012)
        self.assertEqual(len(va), 0)
        self.assertEqual(len(te), 2003)
        self.assertEqual(len(set(tr) | set(te)), 10015)

    def test_create_splits_writes_csvs(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_csv = os.path.join(tmp, "raw.csv")
            with open(raw_csv, "w") as f:
                f.write("id_code,diagnosis\n")
                for i in range(50):
                    f.write(f"img_{i},{i % 5}\n")
            out_dir = os.path.join(tmp, "split")
            counts = create_splits(raw_csv, out_dir, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=7)
            self.assertEqual(counts, {"train": 40, "val": 5, "test": 5})
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "train.csv")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "val.csv")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "test.csv")))


class TestTorchDependentComponents(unittest.TestCase):
    def test_loader_and_relabelable_if_torch_available(self):
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.skipTest("PyTorch not installed in this environment")

        from loader import MedicalImageDataset, RelabelableDataset
        from main import compute_epoch_schedule
        from models import ContrastiveWrapper, SupConLoss, mixup_data

        self.assertEqual(compute_epoch_schedule(30, 10, anneal=True), [30, 27, 24, 21, 18, 15, 12, 9, 6, 3])
        self.assertEqual(compute_epoch_schedule(30, 12, anneal=True)[-2:], [1, 1])
        self.assertEqual(compute_epoch_schedule(30, 3, anneal=False), [30, 30, 30])

        # Verify SupConLoss, mixup_data, and ContrastiveWrapper without network weight downloads
        feats = torch.randn(8, 16, requires_grad=True)
        lbls = torch.tensor([0, 0, 1, 1, 2, 2, 0, 1])
        supcon = SupConLoss(temperature=0.07)
        loss = supcon(feats, lbls)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(feats.grad)

        x_in = torch.randn(4, 3, 8, 8)
        y_in = torch.tensor([0, 1, 2, 0])
        mx, ya, yb, lam = mixup_data(x_in, y_in, alpha=0.0)
        self.assertEqual(lam, 1.0)
        self.assertTrue(torch.equal(mx, x_in))
        mx2, _, _, lam2 = mixup_data(x_in, y_in, alpha=0.25)
        self.assertEqual(mx2.shape, x_in.shape)
        self.assertTrue(0.0 <= lam2 <= 1.0)

        class _DummyEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.body = nn.Linear(12, 16)
                self.fc = nn.Linear(16, 5)

            def forward(self, x):
                return self.fc(self.body(x))

        wrapper = ContrastiveWrapper(_DummyEncoder(), num_classes=5)
        sample_vec = torch.randn(4, 12)
        normed = wrapper(sample_vec)
        self.assertEqual(normed.shape, (4, 16))
        self.assertTrue(torch.allclose(normed.norm(dim=1), torch.ones(4), atol=1e-5))
        logits = wrapper.linear(wrapper.encoder(sample_vec))
        self.assertEqual(logits.shape, (4, 5))

        # Standard images/ layout
        with tempfile.TemporaryDirectory() as tmpdir:
            img_dir = os.path.join(tmpdir, "images")
            os.makedirs(img_dir)
            for i in range(6):
                Image.new("RGB", (32, 32), color=(i * 40, 10, 10)).save(
                    os.path.join(img_dir, f"img_{i}.png")
                )
            csv_path = os.path.join(tmpdir, "train.csv")
            with open(csv_path, "w") as f:
                f.write("id_code,diagnosis\n")
                for i in range(6):
                    f.write(f"img_{i},{i % 3}\n")

            ds = MedicalImageDataset(
                root=tmpdir,
                csv_file=csv_path,
                train=True,
                noise_type="none",
                noise_rate=0.0,
                nb_classes=3,
            )
            self.assertEqual(len(ds), 6)
            rel = RelabelableDataset(ds)
            self.assertEqual(rel.get_label(0), 0)
            rel.relabel(0, 2)
            self.assertEqual(rel.get_label(0), 2)
            self.assertEqual(rel.original_labels[0], 0)
            self.assertEqual(rel.current_labels[0], 2)

        # Kaggle HAM10000 dual-part folder layout + string labels
        with tempfile.TemporaryDirectory() as tmpdir:
            part1 = os.path.join(tmpdir, "HAM10000_images_part_1")
            part2 = os.path.join(tmpdir, "HAM10000_images_part_2")
            os.makedirs(part1)
            os.makedirs(part2)
            Image.new("RGB", (16, 16), color=(10, 20, 30)).save(os.path.join(part1, "ISIC_001.jpg"))
            Image.new("RGB", (16, 16), color=(40, 50, 60)).save(os.path.join(part2, "ISIC_002.jpg"))
            csv_path = os.path.join(tmpdir, "train.csv")
            with open(csv_path, "w") as f:
                f.write("image_id,dx\nISIC_001,nv\nISIC_002,mel\n")

            ham_ds = MedicalImageDataset(
                root=tmpdir,
                csv_file=csv_path,
                train=True,
                noise_type="none",
                noise_rate=0.0,
            )
            self.assertEqual(len(ham_ds), 2)
            self.assertEqual(ham_ds.label_map, {"mel": 0, "nv": 1})


if __name__ == "__main__":
    unittest.main()
