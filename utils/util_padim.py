"""PaDiM (Patch Distribution Modeling) for MVTec AD anomaly detection.

Defard et al. ICPR 2021 — zero-trainable-parameter anomaly detection via
per-patch multivariate Gaussian modeling of pretrained ResNet features.

This module is designed to plug into the federated learning pipeline:
  - Each client extracts features from its local normal-only data.
  - Each client fits per-patch Gaussian statistics (μ, Σ⁻¹, log|Σ|).
  - Server aggregates statistics across clients (weighted average).
  - Global evaluation uses Mahalanobis distance on the aggregated statistics.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as data

from utils.util_logger import logger


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def padim_extract_embeddings(
    extractor: torch.nn.Module,
    loader: data.DataLoader,
    layer_names: Tuple[str, ...],
    device: torch.device,
) -> List[torch.Tensor]:
    """Extract multi-layer patch embeddings from a DataLoader.

    For each image, outputs from the specified layers are interpolated to a
    common spatial size and concatenated channel-wise, producing a [P, D]
    tensor where P = H*W patches and D = sum of layer channel counts.

    Returns:
        List of [P, D] tensors, one per image.
    """
    extractor.eval()
    all_embeddings: List[torch.Tensor] = []

    for batch_data in loader:
        imgs = batch_data[0].to(device)
        B = imgs.shape[0]

        # Process one image at a time to keep GPU memory low when
        # concatenating multi-layer feature maps
        for i in range(B):
            img = imgs[i:i + 1]  # [1, C, H, W]
            _ = extractor(img)
            feats = extractor.features

            # Determine target spatial size
            target_h, target_w = 0, 0
            for name in layer_names:
                f = feats[name]
                if f.shape[-2] * f.shape[-1] > target_h * target_w:
                    target_h, target_w = f.shape[-2], f.shape[-1]

            # Interpolate and concatenate
            upsampled = []
            for name in layer_names:
                f = feats[name]
                if f.shape[-2:] != (target_h, target_w):
                    f = F.interpolate(f, size=(target_h, target_w),
                                      mode="bilinear", align_corners=False)
                upsampled.append(f)

            concat = torch.cat(upsampled, dim=1)  # [1, C_total, H, W]
            _, C, H, W = concat.shape
            patches = concat[0].permute(1, 2, 0).reshape(H * W, C)
            all_embeddings.append(patches.cpu().clone())

    return all_embeddings


# ---------------------------------------------------------------------------
# Dimensionality reduction
# ---------------------------------------------------------------------------

def padim_random_projection(
    total_dim: int,
    target_dim: int,
    seed: int = 42,
) -> torch.Tensor:
    """Create random projection indices for dimensionality reduction.

    If target_dim >= total_dim, returns all indices (no reduction).
    """
    if target_dim >= total_dim:
        return torch.arange(total_dim)
    rng = torch.Generator()
    rng.manual_seed(seed)
    return torch.randperm(total_dim, generator=rng)[:target_dim]


def apply_projection(
    embeddings: List[torch.Tensor],
    indices: torch.Tensor,
) -> List[torch.Tensor]:
    """Apply dimension reduction to embedding list."""
    return [e[:, indices] for e in embeddings]


# ---------------------------------------------------------------------------
# Per-patch Gaussian fitting — memory-efficient incremental version
# ---------------------------------------------------------------------------

@torch.no_grad()
def padim_fit(
    embeddings: List[torch.Tensor],
    eps: float = 1e-5,
    fit_batch_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Fit per-patch multivariate Gaussians incrementally.

    Args:
        embeddings: list of [P, D] tensors, one per training image.
        eps: regularization factor (added to diagonal scaled by mean diag).
        fit_batch_size: number of images processed per accumulation step.

    Returns:
        means:     [P, D]   per-patch mean vectors
        cov_inv:   [P, D, D] per-patch inverse covariance matrices
        cov_logdet: [P]      log-determinant of each covariance
        cov_raw:   [P, D, D] per-patch covariance matrices (before inversion)
        n_samples: int       total number of images
    """
    N = len(embeddings)
    P = embeddings[0].shape[0]
    D = embeddings[0].shape[1]
    num_batches = (N + fit_batch_size - 1) // fit_batch_size

    # ---- Pass 1: accumulate mean ----
    means_sum = torch.zeros(P, D, dtype=torch.float32)
    for b in range(num_batches):
        start = b * fit_batch_size
        end = min(start + fit_batch_size, N)
        batch = torch.stack(embeddings[start:end], dim=0).float()
        means_sum += batch.sum(dim=0)
    means = means_sum / N

    # ---- Pass 2: accumulate outer-product covariance ----
    cov_sum = torch.zeros(P, D, D, dtype=torch.float32)
    for b in range(num_batches):
        start = b * fit_batch_size
        end = min(start + fit_batch_size, N)
        batch = torch.stack(embeddings[start:end], dim=0).float()
        centered = batch - means.unsqueeze(0)  # [B, P, D]
        cp = centered.permute(1, 0, 2)         # [P, B, D]
        cov_sum += torch.bmm(cp.transpose(1, 2), cp)  # [P, D, D]

    cov = cov_sum / (N - 1)

    # Adaptive regularization
    diag_mean = cov.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True)  # [P, 1]
    eye = torch.eye(D, dtype=cov.dtype, device=cov.device).unsqueeze(0)
    cov = cov + (eps * diag_mean.unsqueeze(-1)) * eye

    # Cholesky patch-by-patch to limit peak memory
    chol_batch = 256
    cov_inv = torch.zeros_like(cov)
    cov_logdet = torch.zeros(P, dtype=cov.dtype, device=cov.device)

    for p_start in range(0, P, chol_batch):
        p_end = min(p_start + chol_batch, P)
        cov_chunk = cov[p_start:p_end]
        try:
            L = torch.linalg.cholesky(cov_chunk)
        except RuntimeError:
            reg = cov_chunk + 1e-3 * eye[:1] * diag_mean[p_start:p_end].unsqueeze(-1)
            L = torch.linalg.cholesky(reg)
        cov_inv[p_start:p_end] = torch.cholesky_inverse(L)
        cov_logdet[p_start:p_end] = 2.0 * torch.log(
            torch.diagonal(L, dim1=-2, dim2=-1)
        ).sum(dim=-1)

    return means, cov_inv, cov_logdet, cov, N


# ---------------------------------------------------------------------------
# Mahalanobis-distance scoring
# ---------------------------------------------------------------------------

@torch.no_grad()
def padim_score(
    extractor: torch.nn.Module,
    loader: data.DataLoader,
    layer_names: Tuple[str, ...],
    means: torch.Tensor,
    cov_inv: torch.Tensor,
    projection_indices: torch.Tensor,
    device: torch.device,
    score_batch_size: int = 256,
) -> np.ndarray:
    """Compute image-level anomaly scores via max Mahalanobis distance.

    For each image i:
      score_i = max over patches p of sqrt((x_ip - μ_p)ᵀ Σ_p⁻¹ (x_ip - μ_p))

    Args:
        extractor: feature extractor (eval mode).
        loader: DataLoader yielding (images, labels) batches.
        layer_names: which ResNet layers to use.
        means: [P, D] per-patch means (on CPU).
        cov_inv: [P, D, D] per-patch inverse covariances (on CPU).
        projection_indices: [D'] indices for dimensionality reduction (on CPU).
        device: torch device.
        score_batch_size: patches processed per inner iteration.

    Returns:
        1-D numpy array of anomaly scores (higher = more anomalous).
    """
    extractor.eval()
    all_scores = []
    means_dev = means.to(device)
    cov_inv_dev = cov_inv.to(device)
    proj_idx_dev = projection_indices.to(device)

    # Determine target spatial size from first image
    target_h = target_w = 0
    first_batch = next(iter(loader))
    first_img = first_batch[0][:1].to(device)
    _ = extractor(first_img)
    for name in layer_names:
        f = extractor.features[name]
        if f.shape[-2] * f.shape[-1] > target_h * target_w:
            target_h, target_w = f.shape[-2], f.shape[-1]
    # Re-create iterator so we don't miss the first batch
    loader_iter = iter(loader)

    for batch_data in loader_iter:
        imgs = batch_data[0].to(device)
        B = imgs.shape[0]

        for i in range(B):
            img = imgs[i:i + 1]
            _ = extractor(img)
            feats = extractor.features

            upsampled = []
            for name in layer_names:
                f = feats[name]
                if f.shape[-2:] != (target_h, target_w):
                    f = F.interpolate(f, size=(target_h, target_w),
                                      mode="bilinear", align_corners=False)
                upsampled.append(f)

            concat = torch.cat(upsampled, dim=1)
            _, C, H, W = concat.shape
            patches = concat[0].permute(1, 2, 0).reshape(H * W, C)
            patches = patches[:, proj_idx_dev]  # [P, D']

            diff = patches - means_dev
            left = torch.einsum("pd,pdk->pk", diff, cov_inv_dev)
            m2 = (left * diff).sum(dim=-1)
            all_scores.append(m2.max().cpu().reshape(1))

    return torch.cat(all_scores).numpy()


# ---------------------------------------------------------------------------
# Metrics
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


def evaluate_padim(scores: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Compute AUROC / AP / F1 / Acc from anomaly scores and binary labels."""
    auroc = compute_auroc(scores, labels)
    ap = compute_ap(scores, labels)
    f1 = compute_best_f1(scores, labels)
    preds = (scores >= np.median(scores)).astype(np.int64)
    acc = (preds == labels).mean()
    return {"auroc": auroc, "ap": ap, "f1": f1, "accuracy": acc}
