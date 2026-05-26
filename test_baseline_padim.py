"""PaDiM centralized baseline for MVTec AD anomaly detection.

PaDiM (Patch Distribution Modeling) — Defard et al. ICPR 2021.
- Zero trainable parameters: uses a frozen pretrained ResNet as feature extractor.
- Models per-patch multivariate Gaussians on normal training data.
- Anomaly score = max Mahalanobis distance across all patches.
- Naturally federated-friendly: each client computes local μ, Σ; server averages them.

Usage:
  python test_baseline_padim.py --backbone resnet18 --dims 100 --device cuda
"""
import os
import sys
import time
import argparse
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
from torchvision.models import resnet18, wide_resnet50_2, ResNet18_Weights, Wide_ResNet50_2_Weights

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.util_data import MVTecADDataset, _resolve_mvtec_objects, _get_mvtec_transform

torch.backends.cudnn.benchmark = True


# ---------------------------------------------------------------------------
# Feature extractor — hooks layer1, layer2, layer3 of a ResNet-like backbone
# ---------------------------------------------------------------------------

class ResNetFeatureExtractor(nn.Module):
    """Extract multi-scale features from ResNet layers for PaDiM."""

    def __init__(self, backbone: nn.Module, layer_names: Tuple[str, ...] = ("layer1", "layer2", "layer3")):
        super().__init__()
        self.backbone = backbone
        self.layer_names = layer_names
        self.features: Dict[str, torch.Tensor] = {}

        for name in layer_names:
            layer = dict(backbone.named_modules())[name]
            layer.register_forward_hook(self._make_hook(name))

        # Freeze everything
        for p in self.backbone.parameters():
            p.requires_grad = False

    def _make_hook(self, name: str):
        def hook(module, inp, out):
            self.features[name] = out
        return hook

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        self.features = {}
        _ = self.backbone(x)
        return {k: v.clone() for k, v in self.features.items()}


def build_extractor(backbone_name: str = "resnet18", device: torch.device = None):
    """Build a ResNet feature extractor and return (extractor, output_dims_dict)."""
    if backbone_name == "resnet18":
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        layer_dims = {"layer1": 64, "layer2": 128, "layer3": 256}
    elif backbone_name == "wide_resnet50_2":
        backbone = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        layer_dims = {"layer1": 256, "layer2": 512, "layer3": 1024}
    else:
        raise ValueError(f"Unknown backbone: {backbone_name}")

    extractor = ResNetFeatureExtractor(backbone)
    if device is not None:
        extractor.to(device)
    extractor.eval()
    return extractor, layer_dims


# ---------------------------------------------------------------------------
# PaDiM core: embedding extraction → statistics → scoring
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_embeddings(
    extractor: ResNetFeatureExtractor,
    loader: data.DataLoader,
    layer_names: Tuple[str, ...],
    device: torch.device,
    progress_label: str = "extracting",
) -> List[torch.Tensor]:
    """Extract and concatenate multi-layer patch embeddings for all images.

    Each image → a set of patch vectors of shape [H*W, total_dim], where
    total_dim = sum of channel counts across all selected layers.
    All feature maps are interpolated to a common spatial size (the largest
    among extracted layers) before concatenation.

    Returns:
        embeddings: list of length N_images, each a [num_patches, total_dim] tensor.
    """
    extractor.eval()
    all_embeddings = []

    for i, batch_data in enumerate(loader):
        imgs = batch_data[0].to(device)
        _ = extractor(imgs)
        feats = extractor.features  # dict layer_name -> [B, C, H, W]

        # Determine target spatial size: max H*W among selected layers
        target_size = None
        for name in layer_names:
            f = feats[name]  # [B, C, H, W]
            if target_size is None or f.shape[-2] * f.shape[-1] > target_size[0] * target_size[1]:
                target_size = (f.shape[-2], f.shape[-1])

        # Interpolate all layers to target_size and concatenate channels
        upsampled = []
        for name in layer_names:
            f = feats[name]  # [B, C, H, W]
            if f.shape[-2:] != target_size:
                f = F.interpolate(f, size=target_size, mode="bilinear", align_corners=False)
            upsampled.append(f)

        concat = torch.cat(upsampled, dim=1)  # [B, total_C, H, W]
        B, C, H, W = concat.shape

        # Reshape: each spatial position is a patch embedding
        patches = concat.permute(0, 2, 3, 1).reshape(B, H * W, C)  # [B, N_patches, total_C]

        for b in range(B):
            all_embeddings.append(patches[b].cpu().clone())

        if (i + 1) % 10 == 0:
            print(f"  {progress_label}: {len(all_embeddings)} images processed")

    return all_embeddings


def reduce_dimensionality(
    embeddings: List[torch.Tensor],
    target_dim: int,
    seed: int = 42,
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """Random projection to reduce embedding dimension.

    PaDiM uses a random subset of feature dimensions to make the covariance
    matrix estimation tractable. This returns:
      - reduced embeddings (same spatial structure)
      - the selected index tensor for reproducibility
    """
    total_dim = embeddings[0].shape[-1]
    if target_dim >= total_dim:
        return embeddings, torch.arange(total_dim)

    rng = torch.Generator()
    rng.manual_seed(seed)
    indices = torch.randperm(total_dim, generator=rng)[:target_dim]
    reduced = [e[:, indices] for e in embeddings]
    return reduced, indices


def fit_gaussians(
    embeddings: List[torch.Tensor],
    eps: float = 1e-6,
    fit_batch_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit per-patch multivariate Gaussians — memory-efficient incremental version.

    Computes mean and covariance in two streaming passes to avoid materializing
    the full [N_images, N_patches, D] stacked tensor (which can be 20+ GB).
    """
    N = len(embeddings)
    P = embeddings[0].shape[0]  # number of patches
    D = embeddings[0].shape[1]  # feature dimension

    num_batches = (N + fit_batch_size - 1) // fit_batch_size

    # ---- Pass 1: accumulate mean ----
    means_sum = torch.zeros(P, D, dtype=torch.float32)
    for b in range(num_batches):
        start = b * fit_batch_size
        end = min(start + fit_batch_size, N)
        batch = torch.stack(embeddings[start:end], dim=0).float()  # [B, P, D]
        means_sum += batch.sum(dim=0)
    means = means_sum / N  # [P, D]

    # ---- Pass 2: accumulate outer-product covariance ----
    cov_sum = torch.zeros(P, D, D, dtype=torch.float32)
    for b in range(num_batches):
        start = b * fit_batch_size
        end = min(start + fit_batch_size, N)
        batch = torch.stack(embeddings[start:end], dim=0).float()  # [B, P, D]
        centered = batch - means.unsqueeze(0)  # [B, P, D]
        # For each patch position p: accumulate Σ (x_bp)(x_bp)^T
        # centered: [B, P, D] → permute to [P, B, D]
        cp = centered.permute(1, 0, 2)  # [P, B, D]
        cov_sum += torch.bmm(cp.transpose(1, 2), cp)  # [P, D, D]

    cov = cov_sum / (N - 1)  # [P, D, D]

    # Regularize: add eps * mean(diag) * I for adaptive regularization
    diag_mean = cov.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True)  # [P, 1]
    eye = torch.eye(D, dtype=cov.dtype, device=cov.device).unsqueeze(0)  # [1, D, D]
    cov = cov + (eps * diag_mean.unsqueeze(-1)) * eye

    # Cholesky decomposition patch-by-patch to limit peak memory
    P = cov.shape[0]
    chol_batch = 256  # process this many patches at once
    cov_inv = torch.zeros_like(cov)
    cov_logdet = torch.zeros(P, dtype=cov.dtype, device=cov.device)

    for p_start in range(0, P, chol_batch):
        p_end = min(p_start + chol_batch, P)
        cov_chunk = cov[p_start:p_end]  # [chunk, D, D]
        try:
            L = torch.linalg.cholesky(cov_chunk)
        except RuntimeError:
            # Fallback: add more regularization to fix numerical non-psd
            reg = cov_chunk + 1e-3 * eye[:1] * diag_mean[p_start:p_end].unsqueeze(-1)
            L = torch.linalg.cholesky(reg)
        cov_inv[p_start:p_end] = torch.cholesky_inverse(L)
        cov_logdet[p_start:p_end] = 2.0 * torch.log(
            torch.diagonal(L, dim1=-2, dim2=-1)
        ).sum(dim=-1)

    return means, cov_inv, cov_logdet


@torch.no_grad()
def score_images(
    extractor: ResNetFeatureExtractor,
    loader: data.DataLoader,
    layer_names: Tuple[str, ...],
    means: torch.Tensor,
    cov_inv: torch.Tensor,
    cov_logdet: torch.Tensor,
    reduced_indices: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """Compute Mahalanobis-distance-based anomaly scores for each image.

    For each image i:
      M(x_i) = max over patches p of sqrt((x_ip - μ_p)^T Σ_p^(-1) (x_ip - μ_p))
    The image-level anomaly score is the max patch distance.
    """
    extractor.eval()
    all_scores = []

    target_size = None  # will be determined by feature extractor output (same logic as training)
    for batch_data in loader:
        imgs = batch_data[0].to(device)
        _ = extractor(imgs)
        feats = extractor.features

        if target_size is None:
            for name in layer_names:
                f = feats[name]
                if target_size is None or f.shape[-2] * f.shape[-1] > target_size[0] * target_size[1]:
                    target_size = (f.shape[-2], f.shape[-1])

        upsampled = []
        for name in layer_names:
            f = feats[name]
            if f.shape[-2:] != target_size:
                f = F.interpolate(f, size=target_size, mode="bilinear", align_corners=False)
            upsampled.append(f)

        concat = torch.cat(upsampled, dim=1)  # [B, C, H, W]
        B, C, H, W = concat.shape
        patches = concat.permute(0, 2, 3, 1).reshape(B, H * W, C)  # [B, P, C]

        # Reduce dimensionality
        patches = patches[:, :, reduced_indices.to(device)]  # [B, P, D]

        # Mahalanobis distance patch-by-patch to avoid OOM
        B, P, D = patches.shape
        means_dev = means.to(device)   # [P, D]
        cov_inv_dev = cov_inv.to(device)  # [P, D, D]

        mah2_batch = torch.empty(B, P, device=device)
        patch_chunk = 256  # score this many patches per iteration
        for p_start in range(0, P, patch_chunk):
            p_end = min(p_start + patch_chunk, P)
            pp = patches[:, p_start:p_end, :]          # [B, chunk, D]
            mp = means_dev[p_start:p_end]                # [chunk, D]
            cp = cov_inv_dev[p_start:p_end]              # [chunk, D, D]

            diff = pp - mp.unsqueeze(0)                  # [B, chunk, D]
            # M² = diff @ cov_inv @ diff^T per patch
            # (B, chunk, D) × (chunk, D, D) → einsum
            # For each b, for each chunk: diff[b,c] @ cov_inv[c] @ diff[b,c]
            left = torch.einsum("bcd,cdk->bck", diff, cp)  # [B, chunk, D]
            m2 = (left * diff).sum(dim=-1)                 # [B, chunk]
            mah2_batch[:, p_start:p_end] = m2

        score_batch = mah2_batch.max(dim=1).values  # [B]
        all_scores.append(score_batch.cpu())

        if len(all_scores) % 10 == 0:
            print(f"  scoring: {len(all_scores) * B:.0f} images done")

    return torch.cat(all_scores).numpy()


# ---------------------------------------------------------------------------
# Evaluation — same metrics as the FL code
# ---------------------------------------------------------------------------

def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return 0.5
    desc = np.argsort(scores, kind="mergesort")[::-1]
    labels_sorted = labels[desc].astype(np.float64)
    tps = np.cumsum(labels_sorted)
    fps = np.cumsum(1.0 - labels_sorted)
    tpr = tps / (tps[-1] + 1e-12)
    fpr = fps / (fps[-1] + 1e-12)
    return float(np.trapz(tpr, fpr))


def compute_ap(scores: np.ndarray, labels: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return float(labels.mean())
    desc = np.argsort(scores, kind="mergesort")[::-1]
    labels_sorted = labels[desc].astype(np.float64)
    cum_tp = np.cumsum(labels_sorted)
    precision = cum_tp / (np.arange(len(labels_sorted)) + 1)
    recall = cum_tp / (cum_tp[-1] + 1e-12)
    ap = 0.0
    for i in range(len(recall) - 1):
        ap += (recall[i + 1] - recall[i]) * max(precision[i], precision[i + 1])
    return float(ap)


def compute_best_f1(scores: np.ndarray, labels: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return 0.0
    desc = np.argsort(scores, kind="mergesort")[::-1]
    labels_sorted = labels[desc].astype(np.float64)
    cum_tp = np.cumsum(labels_sorted)
    total_pos = cum_tp[-1]
    if total_pos == 0:
        return 0.0
    precision = cum_tp / (np.arange(len(labels_sorted)) + 1)
    recall = cum_tp / total_pos
    f1_scores = 2.0 * precision * recall / (precision + recall + 1e-12)
    return float(np.max(f1_scores))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="PaDiM baseline for MVTec AD")
    parser.add_argument("--backbone", type=str, default="resnet18",
                        choices=["resnet18", "wide_resnet50_2"])
    parser.add_argument("--dims", type=int, default=100,
                        help="target dimensionality after random projection (-1 = no reduction)")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=7890)
    parser.add_argument("--eps", type=float, default=1e-4,
                        help="regularization added to covariance diagonal")
    parser.add_argument("--object_specific", action="store_true",
                        help="fit one Gaussian model per object category (like FL clients)")
    args = parser.parse_args()

    # Setup
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Data
    dir_data = "./data/"
    mvtec_root = os.path.join(dir_data, "mvtec_ad")
    object_names = _resolve_mvtec_objects(mvtec_root)
    print(f"Objects ({len(object_names)}): {object_names}")

    train_transform = _get_mvtec_transform(args.image_size, is_train=True)
    test_transform = _get_mvtec_transform(args.image_size, is_train=False)

    # For evaluation we need ALL test data (combined)
    test_ds = MVTecADDataset(mvtec_root, object_names, split="test",
                              transform=test_transform)
    test_loader = data.DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                                   num_workers=args.num_workers)
    test_labels = np.array(test_ds.targets, dtype=np.int64)
    print(f"Test: {len(test_ds)} (normal={test_ds.targets.count(0)}, "
          f"anomaly={test_ds.targets.count(1)})")

    # Build extractor
    extractor, layer_dims = build_extractor(args.backbone, device)
    layer_names = tuple(layer_dims.keys())  # ("layer1", "layer2", "layer3")
    total_dim = sum(layer_dims.values())
    print(f"Backbone: {args.backbone}, layers: {layer_names}, total_dim={total_dim}")

    effective_dim = min(args.dims, total_dim) if args.dims > 0 else total_dim
    print(f"Reduced dim: {effective_dim}")

    # ---- Extract training embeddings ----
    t0 = time.perf_counter()
    train_ds = MVTecADDataset(mvtec_root, object_names, split="train",
                               transform=train_transform)
    train_loader = data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=False,
                                    num_workers=args.num_workers)
    print(f"\nTraining set: {len(train_ds)} normal images")
    print("Extracting training embeddings...")
    train_embeddings = extract_embeddings(extractor, train_loader, layer_names, device,
                                           progress_label="train embed")
    print(f"  Done: {len(train_embeddings)} images, "
          f"{train_embeddings[0].shape[0]} patches, dim={train_embeddings[0].shape[1]}")
    print(f"  Time: {time.perf_counter() - t0:.1f}s")

    # ---- Dimensionality reduction ----
    train_embeddings_reduced, reduced_indices = reduce_dimensionality(
        train_embeddings, effective_dim, seed=args.seed
    )
    print(f"Reduced dim: {train_embeddings_reduced[0].shape[1]}")

    # ---- Fit Gaussians ----
    print("Fitting per-patch Gaussians...")
    t1 = time.perf_counter()
    means, cov_inv, cov_logdet = fit_gaussians(train_embeddings_reduced, eps=args.eps)
    print(f"  Done. Means shape: {means.shape}, Cov_inv shape: {cov_inv.shape}")
    print(f"  Time: {time.perf_counter() - t1:.1f}s")

    # ---- Score test images ----
    print("\nComputing test anomaly scores...")
    t2 = time.perf_counter()
    scores = score_images(extractor, test_loader, layer_names, means, cov_inv,
                           cov_logdet, reduced_indices, device)
    print(f"  Done. Time: {time.perf_counter() - t2:.1f}s")

    # ---- Evaluate ----
    auroc = compute_auroc(scores, test_labels)
    ap = compute_ap(scores, test_labels)
    f1 = compute_best_f1(scores, test_labels)
    preds = (scores >= np.median(scores)).astype(np.int64)  # adaptive threshold at median
    acc = (preds == test_labels).mean()

    print(f"\n{'='*60}")
    print(f"PaDiM ({args.backbone}, dim={effective_dim}) — Centralized Baseline")
    print(f"{'='*60}")
    print(f"AUROC:    {auroc:.4f}")
    print(f"AP:       {ap:.4f}")
    print(f"Best F1:  {f1:.4f}")
    print(f"Acc:      {acc:.4f}")
    print(f"Time:     {time.perf_counter() - t0:.1f}s total")

    # Score distribution
    normal_scores = scores[test_labels == 0]
    anomaly_scores = scores[test_labels == 1]
    print(f"\nScore statistics:")
    print(f"  Normal  (n={len(normal_scores)}): mean={normal_scores.mean():.2f}, "
          f"std={normal_scores.std():.2f}, min={normal_scores.min():.2f}, max={normal_scores.max():.2f}")
    print(f"  Anomaly (n={len(anomaly_scores)}): mean={anomaly_scores.mean():.2f}, "
          f"std={anomaly_scores.std():.2f}, min={anomaly_scores.min():.2f}, max={anomaly_scores.max():.2f}")
    if normal_scores.mean() < anomaly_scores.mean():
        print(f"  OK: normal ({normal_scores.mean():.2f}) < anomaly ({anomaly_scores.mean():.2f})")
    else:
        print(f"  PROBLEM: normal >= anomaly!")


if __name__ == "__main__":
    main()
