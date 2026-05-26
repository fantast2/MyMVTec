"""Centralized baseline: train MVTecADResNet on full MVTec AD training set.

Tests both frozen-backbone and unfrozen variants to isolate whether the model
architecture itself can learn anomaly detection on this dataset.
"""
import os
import sys
import time
import copy
import warnings
import argparse
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
from torch.utils.tensorboard import SummaryWriter

# -- project imports --------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.models import MVTecADResNet
from utils.util_data import load_mvtec_ad, _get_mvtec_transform, MVTecADDataset, _resolve_mvtec_objects, create_data_loader

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------
# Evaluation helpers (same logic as fl.py:evaluate_mvtec_ad)
# ---------------------------------------------------------------------

def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return 0.5
    desc = np.argsort(scores, kind="mergesort")[::-1]
    labels = labels[desc].astype(np.float64)
    tps = np.cumsum(labels)
    fps = np.cumsum(1.0 - labels)
    tpr = tps / (tps[-1] + 1e-12)
    fpr = fps / (fps[-1] + 1e-12)
    return float(np.trapz(tpr, fpr))


def compute_ap(scores: np.ndarray, labels: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return float(labels.mean())
    desc = np.argsort(scores, kind="mergesort")[::-1]
    labels = labels[desc].astype(np.float64)
    cum_tp = np.cumsum(labels)
    precision = cum_tp / (np.arange(len(labels)) + 1)
    recall = cum_tp / (cum_tp[-1] + 1e-12)
    ap = 0.0
    for i in range(len(recall) - 1):
        ap += (recall[i + 1] - recall[i]) * max(precision[i], precision[i + 1])
    return float(ap)


def compute_best_f1(scores: np.ndarray, labels: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return 0.0
    desc = np.argsort(scores, kind="mergesort")[::-1]
    labels = labels[desc].astype(np.float64)
    cum_tp = np.cumsum(labels)
    total_pos = cum_tp[-1]
    if total_pos == 0:
        return 0.0
    precision = cum_tp / (np.arange(len(labels)) + 1)
    recall = cum_tp / total_pos
    f1_scores = 2.0 * precision * recall / (precision + recall + 1e-12)
    return float(np.max(f1_scores))


@torch.no_grad()
def evaluate(model: nn.Module, loader: data.DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    criterion = nn.BCEWithLogitsLoss().to(device)
    all_scores = []
    all_labels = []
    total_loss = 0.0

    for batch_data in loader:
        imgs = batch_data[0].to(device)
        targets = batch_data[1].to(device).float()
        outputs = model(imgs).squeeze(-1)
        loss = criterion(outputs, targets)
        total_loss += loss.item()
        scores = torch.sigmoid(outputs).cpu().numpy()
        all_scores.extend(scores.tolist())
        all_labels.extend(targets.cpu().numpy().tolist())

    scores_arr = np.array(all_scores)
    labels_arr = np.array(all_labels).astype(np.int64)

    preds = (scores_arr >= 0.5).astype(np.int64)
    accuracy = (preds == labels_arr).mean()

    return {
        "auroc": compute_auroc(scores_arr, labels_arr),
        "ap": compute_ap(scores_arr, labels_arr),
        "f1": compute_best_f1(scores_arr, labels_arr),
        "accuracy": accuracy,
        "loss": total_loss / max(len(loader), 1),
    }


# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, criterion, device, epoch, args):
    model.train()
    epoch_losses = []
    for i, batch_data in enumerate(loader):
        imgs = batch_data[0].to(device)
        targets = batch_data[1].to(device).float()

        optimizer.zero_grad()
        outputs = model(imgs).squeeze(-1)

        if args.label_smoothing > 0:
            smoothed = targets * (1.0 - args.label_smoothing) + args.label_smoothing / 2.0
            loss = criterion(outputs, smoothed)
        else:
            loss = criterion(outputs, targets)

        loss.backward()
        optimizer.step()
        epoch_losses.append(loss.item())

    return float(np.mean(epoch_losses))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze_backbone", type=int, default=0,
                        help="1 = freeze backbone (original FL behavior), 0 = unfrozen")
    parser.add_argument("--pretrained", type=int, default=1,
                        help="1 = use ImageNet pretrained weights, 0 = random init")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--optimizer", type=str, default="sgd",
                        choices=["sgd", "adam"])
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--label_smoothing", type=float, default=0.1,
                        help="label smoothing epsilon (0 = off, 0.1 = same as FL code)")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--eval_every", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7890)
    args = parser.parse_args()

    # -- setup ---------------------------------------------------------
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # -- data -----------------------------------------------------------
    dir_data = "./data/"
    mvtec_root = os.path.join(dir_data, "mvtec_ad")
    object_names = _resolve_mvtec_objects(mvtec_root)
    print(f"Found {len(object_names)} objects: {object_names}")

    train_transform = _get_mvtec_transform(args.image_size, is_train=True)
    test_transform = _get_mvtec_transform(args.image_size, is_train=False)

    train_ds = MVTecADDataset(mvtec_root, object_names, split="train",
                               transform=train_transform)
    test_ds = MVTecADDataset(mvtec_root, object_names, split="test",
                              transform=test_transform)
    print(f"Train: {len(train_ds)} (all normal), "
          f"Test: {len(test_ds)} (normal={test_ds.targets.count(0)}, "
          f"anomaly={test_ds.targets.count(1)})")

    train_loader = create_data_loader(train_ds, args.batch_size, shuffle=True,
                                       num_workers=args.num_workers)
    test_loader = create_data_loader(test_ds, args.batch_size, shuffle=False,
                                      num_workers=args.num_workers)

    # -- model ----------------------------------------------------------
    tag = "frozen" if args.freeze_backbone else "unfrozen"
    init = "pretrained" if args.pretrained else "random"
    print(f"\n{'='*60}")
    print(f"Baseline: {tag} backbone + {init} init")
    print(f"{'='*60}")

    model = MVTecADResNet(pretrained=bool(args.pretrained),
                           freeze_backbone=bool(args.freeze_backbone))
    model.to(device)

    # Count trainable parameters
    n_total = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_total:,} total, {n_trainable:,} trainable")

    # -- optimizer & criterion ------------------------------------------
    if args.optimizer == "adam":
        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = optim.SGD(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)

    criterion = nn.BCEWithLogitsLoss().to(device)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # -- training loop --------------------------------------------------
    best_auroc = 0.0
    best_state = None
    t_start = time.perf_counter()

    for epoch in range(args.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion,
                                      device, epoch, args)
        scheduler.step()

        if (epoch + 1) % args.eval_every == 0 or epoch == 0:
            metrics = evaluate(model, test_loader, device)
            elapsed = time.perf_counter() - t_start
            impr = "*" if metrics["auroc"] > best_auroc else " "
            print(f"Epoch {epoch+1:3d}/{args.epochs} | "
                  f"train_loss={train_loss:.4f} | "
                  f"AUROC={metrics['auroc']:.4f}{impr} | "
                  f"AP={metrics['ap']:.4f} | "
                  f"F1={metrics['f1']:.4f} | "
                  f"Acc={metrics['accuracy']:.4f} | "
                  f"TestLoss={metrics['loss']:.4f} | "
                  f"time={elapsed:.0f}s")

            if metrics["auroc"] > best_auroc:
                best_auroc = metrics["auroc"]
                best_state = copy.deepcopy(model.state_dict())

    # -- final summary --------------------------------------------------
    print(f"\n{'='*60}")
    print(f"BEST for {tag}+{init}: AUROC={best_auroc:.4f}")
    print(f"{'='*60}")

    # Quick check: what do the raw scores look like?
    if best_state is not None:
        model.load_state_dict(best_state)
    metrics = evaluate(model, test_loader, device)
    print(f"Final scores distribution: check evaluate() for score stats")

    # Additional: dump score stats
    model.eval()
    all_scores = []
    all_labels = []
    with torch.no_grad():
        for batch_data in test_loader:
            imgs = batch_data[0].to(device)
            targets = batch_data[1].float()
            outputs = model(imgs).squeeze(-1)
            scores = torch.sigmoid(outputs).cpu().numpy()
            all_scores.extend(scores.tolist())
            all_labels.extend(targets.numpy().tolist())

    scores_arr = np.array(all_scores)
    labels_arr = np.array(all_labels).astype(np.int64)
    normal_scores = scores_arr[labels_arr == 0]
    anomaly_scores = scores_arr[labels_arr == 1]

    print(f"\nScore statistics:")
    print(f"  Normal  samples (n={len(normal_scores)}): "
          f"mean={normal_scores.mean():.4f}, std={normal_scores.std():.4f}, "
          f"min={normal_scores.min():.4f}, max={normal_scores.max():.4f}")
    print(f"  Anomaly samples (n={len(anomaly_scores)}): "
          f"mean={anomaly_scores.mean():.4f}, std={anomaly_scores.std():.4f}, "
          f"min={anomaly_scores.min():.4f}, max={anomaly_scores.max():.4f}")
    print(f"  Score range: [{scores_arr.min():.6f}, {scores_arr.max():.6f}]")

    if scores_arr.std() < 0.01:
        print("  *** WARNING: Scores have near-zero variance! Model not discriminating. ***")
    elif normal_scores.mean() < anomaly_scores.mean():
        print(f"  OK: normal scores ({normal_scores.mean():.4f}) < anomaly scores ({anomaly_scores.mean():.4f})")
    else:
        print(f"  PROBLEM: normal scores ({normal_scores.mean():.4f}) >= anomaly scores ({anomaly_scores.mean():.4f})")


if __name__ == "__main__":
    main()
