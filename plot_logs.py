"""Plot training loss and confident-pool growth curves from GraDeCAR log files."""

import argparse
import os
import re
from typing import List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROUND_PATTERN = re.compile(r"--- Contrastive Round (\d+)")
FINAL_RETRAIN_PATTERN = re.compile(r"--- Final Retraining")
CONTRASTIVE_LOSS_PATTERN = re.compile(r"Avg Loss:\s*([\d.]+)")
CNN_LOSS_PATTERN = re.compile(
    r"(?<!Final )(?:ResNet|CNN-1) Epoch \d+(?:/\d+)? - Loss:\s*([\d.]+)"
)
POOL_PATTERN = re.compile(r"Updated confident pool:\s*(\d+)\s*/\s*(\d+)\s*\(([\d.]+)%\)")


def parse_training_log(
    log_file: str,
) -> Tuple[List[int], List[Optional[float]], List[Optional[float]], List[float], List[float], List[float]]:
    """Extract per-round losses, iterative epoch losses, and confident pool percentages.

    Stops iterative round/epoch aggregation at `--- Final Retraining` so Stage 3
    weight-reset retraining losses do not overwrite the final round's loss.
    """
    rounds: List[int] = []
    round_contrastive: List[Optional[float]] = []
    round_cnn: List[Optional[float]] = []
    epoch_contrastive: List[float] = []
    epoch_cnn: List[float] = []
    confident_pcts: List[float] = []

    current_round: Optional[int] = None
    last_c_loss: Optional[float] = None
    last_r_loss: Optional[float] = None
    in_final_retrain = False

    with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if FINAL_RETRAIN_PATTERN.search(line):
                if current_round is not None:
                    rounds.append(current_round)
                    round_contrastive.append(last_c_loss)
                    round_cnn.append(last_r_loss)
                    current_round = None
                    last_c_loss = None
                    last_r_loss = None
                in_final_retrain = True
                continue

            if in_final_retrain:
                continue

            round_match = ROUND_PATTERN.search(line)
            if round_match:
                if current_round is not None:
                    rounds.append(current_round)
                    round_contrastive.append(last_c_loss)
                    round_cnn.append(last_r_loss)
                current_round = int(round_match.group(1))
                last_c_loss = None
                last_r_loss = None
                continue

            c_match = CONTRASTIVE_LOSS_PATTERN.search(line)
            if c_match:
                val = float(c_match.group(1))
                last_c_loss = val
                epoch_contrastive.append(val)

            r_match = CNN_LOSS_PATTERN.search(line)
            if r_match:
                val = float(r_match.group(1))
                last_r_loss = val
                epoch_cnn.append(val)

            p_match = POOL_PATTERN.search(line)
            if p_match:
                confident_pcts.append(float(p_match.group(3)))

    if current_round is not None:
        rounds.append(current_round)
        round_contrastive.append(last_c_loss)
        round_cnn.append(last_r_loss)

    return rounds, round_contrastive, round_cnn, epoch_contrastive, epoch_cnn, confident_pcts


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate training loss and confident-subset plots from a GraDeCAR log."
    )
    parser.add_argument(
        "--log_file",
        type=str,
        default="/path/to/outputs/train.log",
        help="Path to captured training stdout/stderr log file.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./plots",
        help="Directory where generated PNG figures will be saved.",
    )
    return parser.parse_args(argv)


def main(args: argparse.Namespace) -> None:
    if not os.path.isfile(args.log_file):
        raise FileNotFoundError(
            f"Log file not found: '{args.log_file}'. Pass a valid log via --log_file."
        )

    os.makedirs(args.output_dir, exist_ok=True)
    rounds, r_con, r_cnn, e_con, e_cnn, pcts = parse_training_log(args.log_file)

    if rounds:
        plt.figure(figsize=(10, 6))
        if any(v is not None for v in r_con):
            plt.plot(rounds, r_con, marker="o", label="Contrastive Branch (End-of-Round Loss)")
        if any(v is not None for v in r_cnn):
            plt.plot(rounds, r_cnn, marker="s", label="CNN Branch (End-of-Round Loss)")
        plt.xlabel("Relabeling Round")
        plt.ylabel("Loss")
        plt.title("GraDeCAR End-of-Round Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        out_path = os.path.join(args.output_dir, "loss_per_round.png")
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"Saved '{out_path}'")

    if e_con or e_cnn:
        plt.figure(figsize=(12, 6))
        if e_con:
            plt.plot(range(1, len(e_con) + 1), e_con, label="Contrastive Branch Loss")
        if e_cnn:
            plt.plot(range(1, len(e_cnn) + 1), e_cnn, linestyle="--", label="CNN Branch Loss")
        plt.xlabel("Global Epoch")
        plt.ylabel("Loss")
        plt.title("GraDeCAR Loss Across Global Epochs")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        out_path = os.path.join(args.output_dir, "loss_per_epoch.png")
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"Saved '{out_path}'")

    if pcts:
        plt.figure(figsize=(10, 5))
        plt.plot(range(1, len(pcts) + 1), pcts, marker="o", label="Confident Subset (%)")
        plt.xlabel("Relabeling Round")
        plt.ylabel("Dataset Portion (%)")
        plt.title("Confident Subset Growth Across Relabeling Rounds")
        plt.ylim(0, 105)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        out_path = os.path.join(args.output_dir, "confident_pool_growth.png")
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"Saved '{out_path}'")


if __name__ == "__main__":
    main(parse_args())
