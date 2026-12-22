"""Train and evaluate a CNN on GTSRB (German Traffic Sign Recognition Benchmark).

Phase 3 version. One run of this script:
  1. loads Train.csv / Test.csv (Kaggle GTSRB layout),
  2. holds out a validation split from the training data (grouped by physical
     sign track, so near-identical frames never sit in both splits),
  3. trains either a small custom CNN or a pretrained ResNet-18,
  4. keeps the weights with the best validation accuracy,
  5. evaluates them on the held-out test set,
  6. writes everything the report needs into --output-dir:
       history.csv              per-epoch loss / accuracy (train + val)
       curves.png               training and validation curves
       confusion_matrix.png     normalised 43x43 confusion matrix (test set)
       classification_report.csv / .txt   per-class precision, recall, F1
       metrics.json             headline numbers + run configuration
       dataset_table.csv        image counts per split
       model.pt                 best checkpoint

Example (Kaggle GPU):
  python src/train.py --data-root /kaggle/input/gtsrb-german-traffic-sign \
      --model smallcnn --epochs 15 --output-dir outputs/smallcnn
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import models

NUM_CLASSES = 43
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- data
class _ImageLoader(Dataset):
    """Reads, optionally ROI-crops, and resizes images once (used for caching)."""

    def __init__(self, root: Path, frame: pd.DataFrame, size: int, roi_crop: bool):
        self.root, self.frame, self.size = root, frame.reset_index(drop=True), size
        cols = {"Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"}
        self.roi_crop = roi_crop and cols.issubset(frame.columns)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        row = self.frame.iloc[i]
        with Image.open(self.root / str(row["Path"])) as img:
            img = img.convert("RGB")
            if self.roi_crop:
                img = img.crop((int(row["Roi.X1"]), int(row["Roi.Y1"]),
                                int(row["Roi.X2"]) + 1, int(row["Roi.Y2"]) + 1))
            img = img.resize((self.size, self.size), Image.BILINEAR)
        arr = torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1)
        return arr, int(row["ClassId"])


def load_split(root: Path, frame: pd.DataFrame, size: int, roi_crop: bool,
               workers: int, desc: str) -> TensorDataset:
    """Load a whole split into memory as uint8 tensors (fast epochs afterwards)."""
    loader = DataLoader(_ImageLoader(root, frame, size, roi_crop), batch_size=512,
                        num_workers=workers, shuffle=False)
    xs, ys = [], []
    start = time.time()
    for x, y in loader:
        xs.append(x)
        ys.append(y)
    print(f"  loaded {desc}: {len(frame)} images in {time.time() - start:.1f}s")
    return TensorDataset(torch.cat(xs), torch.cat(ys))


def track_id(path: str) -> str:
    """GTSRB train files are named <class>_<track>_<frame>.png; return class_track."""
    stem = Path(str(path)).stem.split("_")
    return "_".join(stem[:2]) if len(stem) >= 3 else stem[0]


def grouped_val_split(frame: pd.DataFrame, val_fraction: float, seed: int):
    """Split by sign track so the ~30 frames of one physical sign stay together."""
    rng = random.Random(seed)
    frame = frame.assign(_track=frame["Path"].map(track_id))
    val_tracks = set()
    for _, group in frame.groupby("ClassId"):
        tracks = sorted(group["_track"].unique())
        rng.shuffle(tracks)
        n_val = max(1, round(len(tracks) * val_fraction)) if len(tracks) > 1 else 0
        val_tracks.update(tracks[:n_val])
    is_val = frame["_track"].isin(val_tracks)
    return frame[~is_val].drop(columns="_track"), frame[is_val].drop(columns="_track")


# ------------------------------------------------------------------------- models
class SmallCNN(nn.Module):
    """Compact 3-block CNN baseline (~0.8M parameters)."""

    def __init__(self, classes: int = NUM_CLASSES):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128),
                                      nn.AdaptiveAvgPool2d(4))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 4 * 4, 256), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(256, classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(name: str, pretrained: bool) -> tuple[nn.Module, bool]:
    """Return (model, whether ImageNet weights were actually loaded)."""
    if name == "smallcnn":
        return SmallCNN(), False
    if name == "resnet18":
        loaded = False
        model = models.resnet18(weights=None)
        if pretrained:
            try:
                model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
                loaded = True
            except Exception as exc:  # e.g. Internet switched off on Kaggle
                print(f"  WARNING: could not download ImageNet weights ({exc}); "
                      "training ResNet-18 from scratch instead")
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
        return model, loaded
    raise ValueError(name)


# ---------------------------------------------------------------------- training
def to_input(x_uint8: torch.Tensor, mean, std, device, augment: bool) -> torch.Tensor:
    x = x_uint8.to(device, non_blocking=True).float().div_(255)
    if augment:  # light brightness/contrast jitter; no flips (signs are not symmetric)
        b = x.new_empty(x.size(0), 1, 1, 1).uniform_(0.8, 1.2)
        c = x.new_empty(x.size(0), 1, 1, 1).uniform_(0.8, 1.2)
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - m) * c + m) * b
        x = x.clamp_(0, 1)
    return (x - mean) / std


def run_epoch(model, loader, loss_fn, mean, std, device, optimizer=None, augment=False):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    preds, labels_all = [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            y = y.to(device)
            logits = model(to_input(x, mean, std, device, augment and training))
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            p = logits.argmax(1)
            total_loss += loss.item() * y.size(0)
            correct += (p == y).sum().item()
            total += y.size(0)
            preds.append(p.cpu())
            labels_all.append(y.cpu())
    return (total_loss / total, correct / total,
            torch.cat(preds).numpy(), torch.cat(labels_all).numpy())


# ----------------------------------------------------------------------- outputs
def plot_curves(history: pd.DataFrame, title: str, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(history.epoch, history.train_loss, "o-", label="train")
    axes[0].plot(history.epoch, history.val_loss, "s-", label="validation")
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy loss", title="Loss")
    axes[1].plot(history.epoch, history.train_acc * 100, "o-", label="train")
    axes[1].plot(history.epoch, history.val_acc * 100, "s-", label="validation")
    axes[1].set(xlabel="Epoch", ylabel="Accuracy (%)", title="Accuracy")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, title: str, path: Path):
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set(xlabel="Predicted class", ylabel="True class", title=title,
           xticks=range(0, NUM_CLASSES, 2), yticks=range(0, NUM_CLASSES, 2))
    ax.tick_params(labelsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Fraction of true class")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# -------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, required=True,
                    help="Folder containing Train.csv, Test.csv, Train/ and Test/")
    ap.add_argument("--model", choices=["smallcnn", "resnet18"], default="smallcnn")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--img-size", type=int, default=0,
                    help="Input size in pixels (default: 32 for smallcnn, 64 for resnet18)")
    ap.add_argument("--samples-per-class", type=int, default=0,
                    help="Quick test: use only N training images per class (0 = all)")
    ap.add_argument("--no-roi-crop", action="store_true",
                    help="Do not crop images to the sign bounding box from the CSV")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true",
                    help="Train ResNet-18 from random weights")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", type=Path, default=None)
    args = ap.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or not 0 < args.val_fraction < 1:
        ap.error("epochs and batch size must be positive; val-fraction must be in (0, 1)")
    size = args.img_size or (32 if args.model == "smallcnn" else 64)
    out = args.output_dir or Path("outputs") / args.model
    out.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device} | model: {args.model} | input: {size}x{size}")

    root = args.data_root
    train_csv, test_csv = root / "Train.csv", root / "Test.csv"
    for p in (train_csv, test_csv):
        if not p.is_file():
            ap.error(f"Could not find {p}")
    train_frame = pd.read_csv(train_csv)
    test_frame = pd.read_csv(test_csv)
    if args.samples_per_class:  # kept in memory; nothing is written to the data folder
        train_frame = (train_frame.sample(frac=1, random_state=args.seed)
                       .groupby("ClassId").head(args.samples_per_class))
    train_frame, val_frame = grouped_val_split(train_frame, args.val_fraction, args.seed)

    roi = not args.no_roi_crop
    print("loading images into memory ...")
    train_ds = load_split(root, train_frame, size, roi, args.workers, "train")
    val_ds = load_split(root, val_frame, size, roi, args.workers, "validation")
    test_ds = load_split(root, test_frame, size, roi, args.workers, "test")

    pd.DataFrame({
        "split": ["Train", "Validation", "Test"],
        "images": [len(train_ds), len(val_ds), len(test_ds)],
        "classes": [train_frame.ClassId.nunique(), val_frame.ClassId.nunique(),
                    test_frame.ClassId.nunique()],
    }).to_csv(out / "dataset_table.csv", index=False)

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=512, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=512, pin_memory=pin)

    if args.model == "resnet18":
        mean_v, std_v = IMAGENET_MEAN, IMAGENET_STD
    else:
        mean_v, std_v = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    mean = torch.tensor(mean_v, device=device).view(1, 3, 1, 1)
    std = torch.tensor(std_v, device=device).view(1, 3, 1, 1)

    model, pretrained = build_model(args.model, pretrained=not args.no_pretrained)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,}")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss()

    history, best_acc, best_epoch = [], -1.0, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        tl, ta, _, _ = run_epoch(model, train_loader, loss_fn, mean, std, device,
                                 optimizer, augment=not args.no_augment)
        vl, va, _, _ = run_epoch(model, val_loader, loss_fn, mean, std, device)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": tl, "train_acc": ta,
                        "val_loss": vl, "val_acc": va})
        flag = ""
        if va > best_acc:
            best_acc, best_epoch = va, epoch
            torch.save({"model": args.model, "img_size": size,
                        "state_dict": model.state_dict()}, out / "model.pt")
            flag = "  <- best"
        print(f"epoch {epoch:2d}/{args.epochs}  train loss {tl:.4f} acc {ta:.4f}  "
              f"val loss {vl:.4f} acc {va:.4f}{flag}")
    train_time = time.time() - start

    hist = pd.DataFrame(history)
    hist.to_csv(out / "history.csv", index=False)
    label = {"smallcnn": "Small CNN", "resnet18": "ResNet-18"}[args.model]
    plot_curves(hist, f"{label}: training and validation curves", out / "curves.png")

    # ---- test evaluation with the best checkpoint
    model.load_state_dict(torch.load(out / "model.pt", map_location=device)["state_dict"])
    test_loss, test_acc, preds, labels = run_epoch(model, test_loader, loss_fn, mean, std, device)
    macro_f1 = f1_score(labels, preds, average="macro")
    cm = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))
    plot_confusion(cm, f"{label}: normalised confusion matrix (test set)",
                   out / "confusion_matrix.png")
    np.savetxt(out / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")

    report = classification_report(labels, preds, labels=list(range(NUM_CLASSES)),
                                   digits=4, zero_division=0, output_dict=True)
    pd.DataFrame(report).T.to_csv(out / "classification_report.csv")
    (out / "classification_report.txt").write_text(
        classification_report(labels, preds, labels=list(range(NUM_CLASSES)),
                              digits=4, zero_division=0))

    # most-confused class pairs (useful for the Discussion section)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = [(int(i), int(j), int(off[i, j])) for i, j in
             zip(*np.unravel_index(np.argsort(off, axis=None)[::-1][:5], off.shape)) if off[i, j]]

    metrics = {
        "model": label, "parameters": n_params, "input_size": size,
        "epochs": args.epochs, "best_epoch": best_epoch, "batch_size": args.batch_size,
        "learning_rate": args.lr, "optimizer": "Adam + cosine LR schedule",
        "pretrained": pretrained,
        "roi_crop": roi, "augmentation": not args.no_augment,
        "best_val_accuracy": best_acc, "test_accuracy": float(test_acc),
        "test_macro_f1": float(macro_f1), "test_loss": float(test_loss),
        "train_time_sec": round(train_time, 1), "device": str(device),
        "seed": args.seed, "train_images": len(train_ds), "val_images": len(val_ds),
        "test_images": len(test_ds),
        "top_confusions_true_pred_count": pairs,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nTEST accuracy {test_acc:.4f} | macro F1 {macro_f1:.4f} "
          f"(best val {best_acc:.4f} at epoch {best_epoch}) | {train_time:.0f}s")
    print(f"outputs written to {out}/")


if __name__ == "__main__":
    main()
