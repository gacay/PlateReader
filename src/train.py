"""
Stage 6: train the character classifier.

Writes 3 things: the best weights to models/, a per epoch CSV to results/, and
a line in the model comparison table. Every number the report quotes has to come
from a file this script wrote, not from a screenshot of a terminal.

Run:
    python -m src.train --model cnn_plate_font
    python -m src.train --model mlp_emnist --epochs 5
"""

import argparse
import csv
import json
import os
import platform
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision.transforms import v2 as T

from .config import (
    AUG_BLUR_P, AUG_NOISE_P, AUG_NOISE_STD, AUG_ROTATION, AUG_SCALE,
    AUG_TRANSLATE, BATCH_SIZE, EPOCHS, LEARNING_RATE, MODELS as MODELS_DIR,
    PATIENCE, PIXEL_MEAN, PIXEL_STD, RESULTS, SEED, WEIGHT_DECAY,
)
from .emnist_loader import load_processed
from .model import (
    DATASET_FOR_MODEL, DEFAULT_MODEL, MODEL_NAMES, build_model, count_parameters,
    get_device,
)


def git_commit() -> str:
    """
    The short git commit the run was trained at, or 'unknown' if not a repo.

    Recording this means a number in the results table can be traced back to the
    exact code that produced it, which is what makes a result reproducible.
    """
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def machine_info() -> dict:
    """
    Capture what machine this run happened on.

    Training time only means something next to the hardware that produced it, so
    a 20s epoch on a Windows laptop and a 4s epoch on a desktop GPU can be told
    apart when the logs from several machines are merged.
    """
    return {
        "os": f"{platform.system()} {platform.release()}",
        "cpu": platform.processor() or platform.machine() or "unknown",
        "cores": os.cpu_count(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "hostname": platform.node(),
    }


def set_seeds(seed: int = SEED) -> None:
    """
    Fix every source of randomness we can reach.

    Without this, 2 runs of the same code give different numbers and there is no
    way to tell whether a change helped or the dice rolled better.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_tensor(images: np.ndarray, labels: np.ndarray) -> TensorDataset:
    """
    Turn byte arrays into the scaled float tensors the model expects.

    The scaling here has to match normalize.py. Both use the same PIXEL_MEAN and
    PIXEL_STD from config.py so they cannot drift apart.
    """
    x = torch.from_numpy(images.astype(np.float32) / 255.0)
    x = (x - PIXEL_MEAN) / PIXEL_STD
    x = x.unsqueeze(1)  # add the channel axis: (N, 1, 28, 28)
    y = torch.from_numpy(labels.astype(np.int64))
    return TensorDataset(x, y)


class AugmentingDataset(Dataset):
    """
    Training dataset that perturbs each sample fresh every epoch.

    Real plates arrive rotated a few degrees, shifted by a couple of pixels,
    slightly blurred by the camera, and speckled with sensor noise. Training
    on static images teaches a model that has never seen any of those, so it
    picks up spurious cues (e.g. the exact pixel a stroke starts on) and
    fails on real captures. Augmentation forces it to learn the shape.

    Fill value is -1.0 because the tensors are already normalized to roughly
    [-1, 1], and -1 is the black background.
    """

    def __init__(self, images: np.ndarray, labels: np.ndarray):
        x = torch.from_numpy(images.astype(np.float32) / 255.0)
        x = (x - PIXEL_MEAN) / PIXEL_STD
        self.x = x.unsqueeze(1)                               # (N, 1, 28, 28)
        self.y = torch.from_numpy(labels.astype(np.int64))
        self.affine = T.RandomAffine(
            degrees=AUG_ROTATION,
            translate=(AUG_TRANSLATE, AUG_TRANSLATE),
            scale=AUG_SCALE,
            fill=-1.0,
        )
        self.blur = T.RandomApply(
            [T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=AUG_BLUR_P
        )

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        img = self.affine(self.x[idx])
        img = self.blur(img)
        if torch.rand(()) < AUG_NOISE_P:
            img = img + torch.randn_like(img) * AUG_NOISE_STD
        return img, self.y[idx]


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion, device) -> tuple:
    """Run the model over a loader and return average loss and accuracy."""
    model.eval()
    total_loss, correct, seen = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        out = model(images)
        total_loss += criterion(out, labels).item() * len(labels)
        correct += (out.argmax(dim=1) == labels).sum().item()
        seen += len(labels)
    return total_loss / max(seen, 1), correct / max(seen, 1)


def train(model_name: str = DEFAULT_MODEL, epochs: int = EPOCHS,
          batch_size: int = BATCH_SIZE, lr: float = LEARNING_RATE,
          seed: int = SEED) -> dict:
    """Train one model and write its weights, its log, and its summary row."""
    set_seeds(seed)
    device = get_device()
    print(f"Device: {device}")

    dataset = DATASET_FOR_MODEL[model_name]
    (tr_x, tr_y), (va_x, va_y), (te_x, te_y) = load_processed(dataset)
    print(f"Dataset: {dataset}")
    print(f"Train {len(tr_y)}, validation {len(va_y)}, test {len(te_y)}")

    # A seeded generator makes the shuffle reproducible run to run, so the
    # accuracy numbers in the report can be compared apples to apples.
    loader_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(AugmentingDataset(tr_x, tr_y),
                              batch_size=batch_size, shuffle=True, generator=loader_gen)
    val_loader = DataLoader(to_tensor(va_x, va_y), batch_size=256, shuffle=False)
    test_loader = DataLoader(to_tensor(te_x, te_y), batch_size=256, shuffle=False)

    model = build_model(model_name).to(device)
    params = count_parameters(model)
    print(f"Model: {model_name}, {params:,} learnable parameters")

    # CrossEntropyLoss is log_softmax+NLL fused; the model returns raw logits
    # and this is numerically more stable than doing softmax by hand.
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    # Cosine anneal takes the learning rate from `lr` down toward 0 across the
    # run. Early epochs cover ground quickly, later epochs settle into a
    # minimum instead of bouncing over it.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    log_path = RESULTS / f"train_log_{model_name}.csv"
    weights_path = MODELS_DIR / f"{model_name}.pt"
    best_val = 0.0
    epochs_since_best = 0
    started = time.time()

    with open(log_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "seconds"])

        for epoch in range(1, epochs + 1):
            epoch_start = time.time()
            model.train()
            running_loss, correct, seen = 0.0, 0, 0

            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()          # clear last step's gradients
                out = model(images)
                loss = criterion(out, labels)
                loss.backward()                # work out which way to move
                optimizer.step()               # move the weights

                running_loss += loss.item() * len(labels)
                correct += (out.argmax(dim=1) == labels).sum().item()
                seen += len(labels)

            train_loss = running_loss / seen
            train_acc = correct / seen
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)
            current_lr = optimizer.param_groups[0]["lr"]
            scheduler.step()
            elapsed = time.time() - epoch_start

            writer.writerow([epoch, f"{train_loss:.4f}", f"{train_acc:.4f}",
                             f"{val_loss:.4f}", f"{val_acc:.4f}",
                             f"{current_lr:.5f}", f"{elapsed:.1f}"])
            print(f"epoch {epoch:>2}  train {train_acc:.4f}  val {val_acc:.4f}  "
                  f"loss {train_loss:.4f}  lr {current_lr:.5f}  {elapsed:.1f}s")

            # Keep the best weights, not the last ones. The last epoch is often
            # slightly overfit compared to the best one.
            if val_acc > best_val:
                best_val = val_acc
                epochs_since_best = 0
                torch.save(model.state_dict(), weights_path)
            else:
                epochs_since_best += 1
                if epochs_since_best >= PATIENCE:
                    print(f"No val improvement in {PATIENCE} epochs; stopping early.")
                    break

    total_time = time.time() - started
    model.load_state_dict(torch.load(weights_path, map_location=device))
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)

    summary = {
        "model": model_name,
        "parameters": params,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "seed": seed,
        "train_size": int(len(tr_y)),
        "val_size": int(len(va_y)),
        "test_size": int(len(te_y)),
        "best_val_accuracy": round(best_val, 4),
        "test_accuracy": round(test_acc, 4),
        "training_seconds": round(total_time, 1),
        "weights": str(weights_path.relative_to(weights_path.parents[1])),
        # Reproducibility: a 118.8s time and a 99.9% accuracy mean nothing
        # without knowing which machine and which code produced them.
        "device": str(device),
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "git_commit": git_commit(),
        **machine_info(),
    }

    print(f"\nBest validation accuracy: {best_val:.4f}")
    print(f"Held-out test accuracy:   {test_acc:.4f}")
    print(f"Weights saved to {weights_path}")

    update_comparison(summary)
    append_history(summary)
    return summary


def append_history(summary: dict) -> None:
    """
    Append this run to a log that is never rewritten, only added to.

    One JSON object per line (JSONL). Because it is append-only, the file from
    two machines can be merged by simply concatenating them, which is what
    scripts/merge_logs.py does. This is the record you compare machines with.
    """
    with open(RESULTS / "train_history.jsonl", "a") as fh:
        fh.write(json.dumps(summary) + "\n")


def update_comparison(summary: dict) -> None:
    """
    Keep one comparison table covering every model we have trained.

    This is story PR-17. The product lead reads this file, not the terminal.
    """
    path = RESULTS / "model_comparison.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    rows = [r for r in rows if r["model"] != summary["model"]]
    rows.append(summary)
    rows.sort(key=lambda r: -r["test_accuracy"])
    path.write_text(json.dumps(rows, indent=2))

    # Build the column list from the union of every row's keys, newest schema
    # first. Older rows written before a field existed simply get a blank in
    # that column (restval) instead of crashing the writer.
    fieldnames = list(summary.keys())
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    csv_path = RESULTS / "model_comparison.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Comparison table updated: {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the character classifier.")
    parser.add_argument("--model", choices=MODEL_NAMES, default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    train(args.model, args.epochs, args.batch_size, args.lr, args.seed)


if __name__ == "__main__":
    main()
