"""
Data loading for SICAPv2.

We use the official patient-wise split:
    train: partition/Validation/Val1/Train.xlsx  (7,472 patches)
    val:   partition/Validation/Val1/Test.xlsx   (2,487 patches)
    test:  partition/Test/Test.xlsx              (2,122 patches)

Labels: 0 = NC, 1 = G3, 2 = G4, 3 = G5

Example:
    from dataset import get_dataloaders, get_class_weights
    loaders = get_dataloaders(batch_size=32)
    criterion = torch.nn.CrossEntropyLoss(weight=get_class_weights().to(device))
    for images, labels, names in loaders["train"]:
        ...

Run `python dataset.py --small 200` to check that the data loads.
"""

import argparse
import os
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

CLASS_NAMES = ["NC", "G3", "G4", "G5"]  # same order as the columns in the xlsx files
IMAGE_SIZE = 224

# ImageNet normalization (the ResNet is pretrained on ImageNet)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

SPLIT_FILES = {
    "train": "partition/Validation/Val1/Train.xlsx",
    "val": "partition/Validation/Val1/Test.xlsx",
    "test": "partition/Test/Test.xlsx",
}

# By default the data folder is expected next to the repo.
DEFAULT_DATA_ROOT = Path(__file__).resolve().parent.parent / "data" / "SICAPv2"


def get_data_root(data_root=None):
    root = Path(data_root or os.environ.get("SICAP_ROOT") or DEFAULT_DATA_ROOT)
    if not (root / "images").is_dir():
        raise FileNotFoundError(
            f"Could not find SICAPv2 at {root}. It should contain 'images/' and "
            f"'partition/'. Pass --data-root or set SICAP_ROOT."
        )
    return root


# ---------------------------------------------------------------------------
# Split tables
# ---------------------------------------------------------------------------

def read_split(data_root, split):
    """Read one split file and return image_name, label and slide_id."""
    df = pd.read_excel(Path(data_root) / SPLIT_FILES[split])
    # labels are one-hot in the file, convert to 0-3
    df["label"] = df[CLASS_NAMES].to_numpy().argmax(axis=1)
    df["slide_id"] = df["image_name"].str.split("_").str[0]
    return df[["image_name", "label", "slide_id"]].reset_index(drop=True)


def check_no_patient_leakage(data_root, tables):
    """Raise an error if a patient appears in more than one split."""
    wsi = pd.read_excel(Path(data_root) / "wsi_labels.xlsx")
    slide_to_patient = dict(zip(wsi["slide_id"].astype(str), wsi["patient_id"]))
    patients = {
        split: set(df["slide_id"].map(slide_to_patient)) for split, df in tables.items()
    }
    splits = list(patients)
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            shared = patients[splits[i]] & patients[splits[j]]
            if shared:
                raise RuntimeError(
                    f"Patient leakage: {len(shared)} patients in both "
                    f"{splits[i]} and {splits[j]}"
                )
    return {split: len(p) for split, p in patients.items()}


def get_class_weights(data_root=None):
    """Class weights for the loss, computed from the training split: total / (4 * count)."""
    train = read_split(get_data_root(data_root), "train")
    counts = train["label"].value_counts().reindex(range(len(CLASS_NAMES)), fill_value=0)
    if (counts == 0).any():
        raise ValueError(f"A class has no training patches: {counts.to_dict()}")
    weights = len(train) / (len(CLASS_NAMES) * counts.to_numpy())
    return torch.tensor(weights, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------


def get_transforms(train):
    if train:
        return transforms.Compose([
            # random crop (70-100% of the patch), resized to 224
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
            # orientation doesn't matter for tissue
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomChoice([transforms.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
            # stain variation
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.08),
            # slight blur on some images
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    # no augmentation for val/test
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SicapDataset(Dataset):
    def __init__(self, data_root, table, transform):
        self.image_dir = Path(data_root) / "images"
        self.table = table
        self.transform = transform

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        row = self.table.iloc[i]
        image = Image.open(self.image_dir / row["image_name"]).convert("RGB")
        return self.transform(image), int(row["label"]), row["image_name"]


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

def get_dataloaders(data_root=None, batch_size=32, num_workers=0, small=None, seed=0):
    """
    Returns a dict with "train", "val" and "test" loaders.

    small: use only this many random images per split (for quick tests)
    seed:  shuffling seed, use a different one for each ensemble model
    """
    root = get_data_root(data_root)
    tables = {split: read_split(root, split) for split in SPLIT_FILES}
    check_no_patient_leakage(root, tables)

    if small:
        tables = {
            split: df.sample(n=min(small, len(df)), random_state=seed).reset_index(drop=True)
            for split, df in tables.items()
        }

    generator = torch.Generator().manual_seed(seed)
    loaders = {}
    for split, df in tables.items():
        is_train = split == "train"
        loaders[split] = DataLoader(
            SicapDataset(root, df, get_transforms(train=is_train)),
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            generator=generator if is_train else None,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders


# ---------------------------------------------------------------------------
# Quick check: python dataset.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check the SICAPv2 data loader")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--small", type=int, default=None, help="images per split, e.g. 200")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    root = get_data_root(args.data_root)
    print(f"Data folder: {root}\n")

    full = {split: read_split(root, split) for split in SPLIT_FILES}
    n_patients = check_no_patient_leakage(root, full)
    total = sum(len(df) for df in full.values())
    # percentages rounded so they add up to 100
    exact = {split: 100 * len(df) / total for split, df in full.items()}
    pct = {split: int(p) for split, p in exact.items()}
    leftover = 100 - sum(pct.values())
    for split in sorted(exact, key=lambda s: exact[s] - pct[s], reverse=True)[:leftover]:
        pct[split] += 1
    print("Full split (patient-wise, no leakage):")
    for split, df in full.items():
        counts = df["label"].value_counts().reindex(range(4), fill_value=0)
        per_class = ", ".join(f"{CLASS_NAMES[c]}={counts[c]}" for c in range(4))
        print(f"  {split:5s}: {len(df):5d} patches ({pct[split]:3d}%), "
              f"{n_patients[split]:3d} patients | {per_class}")

    weights = get_class_weights(args.data_root)
    print("\nClass weights for the loss (from train split): " +
          ", ".join(f"{CLASS_NAMES[c]}={w:.3f}" for c, w in enumerate(weights.tolist())))

    missing = [n for df in full.values() for n in df["image_name"]
               if not (root / "images" / n).exists()]
    print(f"\nMissing image files: {len(missing)}")

    loaders = get_dataloaders(args.data_root, args.batch_size, args.num_workers, args.small)
    print(f"\nLoading one batch from each split"
          f"{f' (small mode: {args.small} images per split)' if args.small else ''}:")
    for split, loader in loaders.items():
        images, labels, names = next(iter(loader))
        print(f"  {split:5s}: images {tuple(images.shape)}, labels {labels[:8].tolist()}..., "
              f"first file {names[0]}")

    print("\nAll good! The data loader works.")