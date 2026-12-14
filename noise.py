"""Synthetic label noise injection utilities for GraDeCAR.

Implements the symmetric, structured (ordinal-adjacent), and pairflip
noise transition matrices described in Section 4.2 of the GraDeCAR paper
(WACVW 2026).
"""

from typing import Optional, Tuple
import numpy as np


def multiclass_noisify(
    y: np.ndarray,
    P: np.ndarray,
    random_state: int = 7,
) -> np.ndarray:
    """Flip class labels according to transition probability matrix P.

    Args:
        y: 1D integer array of ground-truth class indices in [0, C - 1].
        P: (C, C) row-stochastic noise transition matrix where P[i, j] is the
            probability that true class i is observed as noisy class j.
        random_state: Random seed for reproducible corruption.

    Returns:
        1D integer array of corrupted labels with the same shape as y.
    """
    y = np.asarray(y, dtype=np.int64)
    assert P.ndim == 2 and P.shape[0] == P.shape[1], "Transition matrix P must be square."
    assert len(y) == 0 or (np.min(y) >= 0 and np.max(y) < P.shape[0]), (
        f"Labels must be in [0, {P.shape[0] - 1}]."
    )
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-6), "Each row of P must sum to 1."

    new_y = y.copy()
    flipper = np.random.RandomState(random_state)

    for idx in range(y.shape[0]):
        true_cls = int(y[idx])
        flipped = flipper.multinomial(1, P[true_cls, :], 1)[0]
        new_y[idx] = int(np.argmax(flipped))

    return new_y


def noisify_symmetric(
    y_train: np.ndarray,
    noise: float,
    nb_classes: int,
    random_state: int = 7,
    verbose: bool = True,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Inject uniform symmetric label noise across all incorrect classes."""
    y_train = np.asarray(y_train, dtype=np.int64)
    if nb_classes < 2:
        raise ValueError("nb_classes must be at least 2 for noise injection.")

    P = np.eye(nb_classes, dtype=np.float64)
    actual_noise = 0.0

    if noise > 0.0:
        P = np.full((nb_classes, nb_classes), noise / (nb_classes - 1), dtype=np.float64)
        np.fill_diagonal(P, 1.0 - noise)
        y_noisy = multiclass_noisify(y_train, P=P, random_state=random_state)
        actual_noise = float((y_noisy != y_train).mean())
    else:
        y_noisy = y_train.copy()

    if verbose:
        print(f"Symmetric Transition Matrix (actual noise = {actual_noise:.2f}):\n{P}")

    return y_noisy, actual_noise, P


def noisify_structured(
    y_train: np.ndarray,
    noise: float,
    nb_classes: int,
    random_state: int = 7,
    verbose: bool = True,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Inject structured (ordinal-adjacent) label noise.

    Adjacent classes (|i - j| == 1) receive higher flip probability than
    distant classes (|i - j| > 1), reflecting clinical grading ambiguity
    on ordinal datasets such as APTOS 2019.
    """
    y_train = np.asarray(y_train, dtype=np.int64)
    if nb_classes < 2:
        raise ValueError("nb_classes must be at least 2 for noise injection.")

    P = np.eye(nb_classes, dtype=np.float64)
    actual_noise = 0.0

    if noise > 0.0:
        P = np.eye(nb_classes, dtype=np.float64) * (1.0 - noise)
        n_adj = noise * 0.8
        n_other = (noise * 0.2 / (nb_classes - 2)) if nb_classes > 2 else 0.0

        for i in range(nb_classes):
            if i > 0:
                P[i, i - 1] = n_adj / 2.0
            if i < nb_classes - 1:
                P[i, i + 1] = n_adj / 2.0
            for j in range(nb_classes):
                if j != i and abs(i - j) > 1:
                    P[i, j] = n_other

        P /= P.sum(axis=1, keepdims=True)
        y_noisy = multiclass_noisify(y_train, P=P, random_state=random_state)
        actual_noise = float((y_noisy != y_train).mean())
    else:
        y_noisy = y_train.copy()

    if verbose:
        print(f"Structured Transition Matrix (actual noise = {actual_noise:.2f}):\n{P}")

    return y_noisy, actual_noise, P


def noisify_pairflip(
    y_train: np.ndarray,
    noise: float,
    nb_classes: int,
    random_state: int = 7,
    verbose: bool = True,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Inject cyclic pairflip noise (class i flips to (i + 1) % C)."""
    y_train = np.asarray(y_train, dtype=np.int64)
    if nb_classes < 2:
        raise ValueError("nb_classes must be at least 2 for noise injection.")

    P = np.eye(nb_classes, dtype=np.float64)
    actual_noise = 0.0

    if noise > 0.0:
        P = np.zeros((nb_classes, nb_classes), dtype=np.float64)
        for i in range(nb_classes):
            P[i, i] = 1.0 - noise
            P[i, (i + 1) % nb_classes] = noise
        y_noisy = multiclass_noisify(y_train, P=P, random_state=random_state)
        actual_noise = float((y_noisy != y_train).mean())
    else:
        y_noisy = y_train.copy()

    if verbose:
        print(f"Pairflip Transition Matrix (actual noise = {actual_noise:.2f}):\n{P}")

    return y_noisy, actual_noise, P


def inject_label_noise(
    train_labels: np.ndarray,
    noise_type: Optional[str],
    noise_rate: float,
    nb_classes: int,
    random_state: int = 7,
    verbose: bool = True,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Dispatch synthetic label noise injection by noise_type.

    Args:
        train_labels: Array of clean training labels.
        noise_type: One of None, 'none', 'symmetric', 'structured', 'pairflip'.
        noise_rate: Target corruption rate in [0.0, 1.0).
        nb_classes: Total number of classes.
        random_state: Random seed for reproducibility.
        verbose: Whether to print the transition matrix and actual noise rate.

    Returns:
        Tuple of (noisy_labels, actual_noise_rate, transition_matrix).
    """
    train_labels = np.asarray(train_labels, dtype=np.int64)
    if noise_type is None or str(noise_type).lower() == "none" or noise_rate <= 0.0:
        return train_labels.copy(), 0.0, np.eye(nb_classes, dtype=np.float64)

    noise_key = str(noise_type).lower()
    if noise_key == "symmetric":
        return noisify_symmetric(train_labels, noise_rate, nb_classes, random_state, verbose)
    if noise_key == "structured":
        return noisify_structured(train_labels, noise_rate, nb_classes, random_state, verbose)
    if noise_key == "pairflip":
        return noisify_pairflip(train_labels, noise_rate, nb_classes, random_state, verbose)

    raise ValueError(
        f"Unsupported noise_type '{noise_type}'. "
        "Choose from 'none', 'symmetric', 'structured', or 'pairflip'."
    )
