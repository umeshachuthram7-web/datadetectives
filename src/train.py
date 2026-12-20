"""Train a compact CNN baseline on a GTSRB CSV-based training directory."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class GTSRBCsv(Dataset):
    def __init__(self, root: Path, csv_path: Path, size: int = 32):
        self.root = root
        self.frame = pd.read_csv(csv_path)
        self.transform = transforms.Compose([
            transforms.Resize((size, size)), transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        image_path = self.root / str(row["Path"])
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = self.transform(image)
        return image, int(row["ClassId"])


class SmallCNN(nn.Module):
    def __init__(self, classes: int = 43):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(96, classes)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Directory containing Train.csv and image paths referenced by it")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--samples-per-class", type=int, default=0,
                        help="Balanced subset size per class; 0 uses all rows")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs/model.pt"))
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    root = args.data_root
    csv_path = root / "Train.csv"
    if not csv_path.is_file():
        parser.error(f"Could not find {csv_path}")
    frame = pd.read_csv(csv_path)
    if args.samples_per_class:
        frame = (frame.groupby("ClassId", group_keys=False)
                 .sample(n=args.samples_per_class, random_state=args.seed))
        csv_path = root / ".gtsrb_balanced_temporary.csv"
        frame.to_csv(csv_path, index=False)

    dataset = GTSRBCsv(root, csv_path)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, pin_memory=torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(args.epochs):
        model.train()
        correct = total = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.numel()
        print(f"epoch {epoch + 1}/{args.epochs}: train_accuracy={correct / total:.4f} ({correct}/{total})")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.cpu().state_dict(), "classes": 43,
                "seed": args.seed, "epochs": args.epochs,
                "samples": len(dataset)}, args.output)
    print(f"saved checkpoint: {args.output}")
    if args.samples_per_class:
        csv_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
