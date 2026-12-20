"""
train.py - Trains ResNet-18 (Baseline + Deep Ensemble) on SICAPv2.

quick Laptop-Test (ThinkPad E14, CPU):
    python train.py --small 100 --epochs 1 --seeds 0 1

full Training (GPU-PC, 5 Ensemble-models):
    python train.py --epochs 15 --seeds 0 1 2 3 4 --num-workers 4
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

from dataset import get_class_weights, get_dataloaders
from results_io import save_results


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(num_classes: int = 4, dropout: float = 0.0) -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    in_features = model.fc.in_features
    if dropout > 0.0:
        model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
    else:
        model.fc = nn.Linear(in_features, num_classes)
    return model


@torch.no_grad()
def predict(model: nn.Module, loader, device: torch.device):
    model.eval()
    all_logits, all_labels, all_names = [], [], []
    for images, labels, names in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images).cpu().numpy()
        all_logits.append(logits)
        all_labels.append(labels.numpy())
        all_names.extend(names)
    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    return all_names, labels, logits, probs


def train_one_seed(seed: int, args, device: torch.device):
    print(f"\n=== Training Seed {seed} on {device} ===")
    set_seed(seed)

    loaders = get_dataloaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        small=args.small,
        seed=seed,
    )
    weights = get_class_weights(args.data_root).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    model = build_model(num_classes=4, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    ckpt_dir = Path(args.checkpoints_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / f"resnet18_seed{seed}.pt"
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for images, labels, _ in loaders["train"]:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * labels.size(0)
            train_correct += (logits.argmax(dim=1) == labels).sum().item()
            train_total += labels.size(0)

        scheduler.step()

        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels, _ in loaders["val"]:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                logits = model(images)
                loss = criterion(logits, labels)
                val_loss += loss.item() * labels.size(0)
                val_correct += (logits.argmax(dim=1) == labels).sum().item()
                val_total += labels.size(0)

        tr_loss, tr_acc = train_loss / train_total, train_correct / train_total
        va_loss, va_acc = val_loss / val_total, val_correct / val_total
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train loss {tr_loss:.4f}, acc {tr_acc:.3f} | "
            f"val loss {va_loss:.4f}, acc {va_acc:.3f}"
        )

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(model.state_dict(), best_path)

    print(f"Best checkpoint saved to {best_path} (val_loss={best_val_loss:.4f})")
    model.load_state_dict(torch.load(best_path, map_location=device))
    val_out = predict(model, loaders["val"], device)
    test_out = predict(model, loaders["test"], device)
    return val_out, test_out

# Test with default parameters for the training current run was done with:
# final run was with: 15 epochs, learning rate 1e-4, weight decay 1e-4, batch size 32, dropout 0.0, 5 seeds (0-4), num workers 4
# command:
# python train.py --epochs 15 --seeds 0 1 2 3 4 --lr 1e-4 --weight-decay 1e-4 --num-workers 4 --out-dir results/run_lr1e4 --checkpoints-dir checkpoints_lr1e4
def main():
    parser = argparse.ArgumentParser(description="Train ResNet-18 Baseline + Deep Ensemble")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--small", type=int, default=None, help="for example 100 for Laptop-Test")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--checkpoints-dir", default="checkpoints")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "train_config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    val_logits_list, test_logits_list, test_probs_list = [], [], []
    test_names = test_labels = val_labels = None

    for seed in args.seeds:
        (_, v_labels, v_logits, _), (t_names, t_labels, t_logits, t_probs) = train_one_seed(
            seed, args, device
        )
        if test_names is None:
            test_names, test_labels, val_labels = t_names, t_labels, v_labels
        val_logits_list.append(v_logits)
        test_logits_list.append(t_logits)
        test_probs_list.append(t_probs)

    val_logits = np.stack(val_logits_list, axis=0)      # [M, N_val, 4]
    test_logits = np.stack(test_logits_list, axis=0)    # [M, N_test, 4]
    test_probs = np.stack(test_probs_list, axis=0)      # [M, N_test, 4]

    # 1. Baseline = erstes Modell (Seed 0)
    save_results(out_dir / "baseline.csv", test_names, test_labels, test_probs[0])
    np.save(out_dir / "baseline_logits.npy", test_logits[0])
    np.save(out_dir / "baseline_val_logits.npy", val_logits[0])

    # 2. Deep Ensemble = Mean of the Softmax-Probabilities of all seeds
    if len(args.seeds) > 1:
        save_results(
            out_dir / "ensemble.csv",
            test_names,
            test_labels,
            test_probs.mean(axis=0),
            samples=test_probs,
        )
        np.save(out_dir / "ensemble_logits.npy", test_logits)
        np.save(out_dir / "ensemble_val_logits.npy", val_logits)

    np.save(out_dir / "val_labels.npy", val_labels)
    print(f"\nFertig! Ergebnisse gespeichert in {out_dir}/")


if __name__ == "__main__":
    main()