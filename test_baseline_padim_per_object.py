"""Per-object PaDiM baseline: fit one Gaussian model per MVTec AD object category.

This directly mirrors the FL scenario where each client owns exactly one object.
Shows the ceiling PaDiM can reach in federated per-client settings.
"""
import os
import sys
import time
import argparse
import random

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as data

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_baseline_padim import (
    build_extractor, extract_embeddings, reduce_dimensionality,
    fit_gaussians, score_images, compute_auroc, compute_ap, compute_best_f1,
)
from utils.util_data import MVTecADDataset, _resolve_mvtec_objects, _get_mvtec_transform

torch.backends.cudnn.benchmark = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", type=str, default="resnet18")
    parser.add_argument("--dims", type=int, default=200)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=7890)
    parser.add_argument("--eps", type=float, default=1e-5)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    dir_data = "./data/"
    mvtec_root = os.path.join(dir_data, "mvtec_ad")
    object_names = _resolve_mvtec_objects(mvtec_root)

    train_transform = _get_mvtec_transform(args.image_size, is_train=True)
    test_transform = _get_mvtec_transform(args.image_size, is_train=False)

    extractor, layer_dims = build_extractor(args.backbone, device)
    layer_names = tuple(layer_dims.keys())
    total_dim = sum(layer_dims.values())
    effective_dim = min(args.dims, total_dim) if args.dims > 0 else total_dim

    print(f"\n{'='*65}")
    print(f"Per-Object PaDiM ({args.backbone}, dim={effective_dim})")
    print(f"{'='*65}")

    # Fit a random projection ONCE on all training data (same as global approach)
    # We'll reuse this projection for per-object models
    full_train_ds = MVTecADDataset(mvtec_root, object_names, split="train",
                                    transform=train_transform)
    full_train_loader = data.DataLoader(full_train_ds, batch_size=args.batch_size,
                                         shuffle=False, num_workers=args.num_workers)
    t0 = time.perf_counter()
    print("Computing global random projection indices...")
    all_embeddings = extract_embeddings(extractor, full_train_loader, layer_names,
                                         device, progress_label="global embed")
    _, reduced_indices = reduce_dimensionality(all_embeddings, effective_dim, seed=args.seed)
    del all_embeddings  # free memory
    print(f"  Done ({time.perf_counter()-t0:.1f}s)")

    all_test_scores = []
    all_test_labels = []
    per_object_results = []

    print(f"\n{'Object':<18s} {'Train':>6s} {'Test(N)':>7s} {'Test(A)':>7s} "
          f"{'AUROC':>8s} {'AP':>8s} {'F1':>8s} {'Acc':>8s}")
    print("-" * 75)

    for obj_name in object_names:
        t_obj = time.perf_counter()

        # Per-object datasets
        obj_train_ds = MVTecADDataset(mvtec_root, [obj_name], split="train",
                                       transform=train_transform)
        obj_test_ds = MVTecADDataset(mvtec_root, [obj_name], split="test",
                                      transform=test_transform)

        n_train = len(obj_train_ds)
        n_test_n = obj_test_ds.targets.count(0)
        n_test_a = obj_test_ds.targets.count(1)
        test_labels = np.array(obj_test_ds.targets, dtype=np.int64)

        # Extract training embeddings for this object
        obj_train_loader = data.DataLoader(obj_train_ds, batch_size=args.batch_size,
                                            shuffle=False, num_workers=args.num_workers)
        train_emb = extract_embeddings(extractor, obj_train_loader, layer_names,
                                        device, progress_label=f"  {obj_name} train")
        train_emb_red = [e[:, reduced_indices] for e in train_emb]

        # Fit Gaussian
        means, cov_inv, cov_logdet = fit_gaussians(train_emb_red, eps=args.eps)

        # Score test images
        obj_test_loader = data.DataLoader(obj_test_ds, batch_size=args.batch_size,
                                           shuffle=False, num_workers=args.num_workers)
        scores = score_images(extractor, obj_test_loader, layer_names, means,
                               cov_inv, cov_logdet, reduced_indices, device)

        auroc = compute_auroc(scores, test_labels)
        ap = compute_ap(scores, test_labels)
        f1 = compute_best_f1(scores, test_labels)
        preds = (scores >= np.median(scores)).astype(np.int64)
        acc = (preds == test_labels).mean()

        per_object_results.append({
            "object": obj_name, "auroc": auroc, "ap": ap, "f1": f1, "acc": acc,
            "n_train": n_train, "n_test_n": n_test_n, "n_test_a": n_test_a,
        })

        print(f"{obj_name:<18s} {n_train:>6d} {n_test_n:>7d} {n_test_a:>7d} "
              f"{auroc:>8.4f} {ap:>8.4f} {f1:>8.4f} {acc:>8.4f}")

        all_test_scores.append(scores)
        all_test_labels.append(test_labels)

        # Clean up
        del train_emb, train_emb_red, means, cov_inv, cov_logdet

    # ---- Global metrics (concatenate per-object scores) ----
    global_scores = np.concatenate(all_test_scores)
    global_labels = np.concatenate(all_test_labels)
    global_auroc = compute_auroc(global_scores, global_labels)
    global_ap = compute_ap(global_scores, global_labels)
    global_f1 = compute_best_f1(global_scores, global_labels)

    aurocs = [r["auroc"] for r in per_object_results]
    print("-" * 75)
    print(f"{'MEAN (per-object)':<18s} {'':>6s} {'':>7s} {'':>7s} "
          f"{np.mean(aurocs):>8.4f} {np.mean([r['ap'] for r in per_object_results]):>8.4f} "
          f"{np.mean([r['f1'] for r in per_object_results]):>8.4f}")
    print(f"{'GLOBAL (concat)':<18s} {'':>6s} {'':>7s} {'':>7s} "
          f"{global_auroc:>8.4f} {global_ap:>8.4f} {global_f1:>8.4f}")
    print(f"\nTotal time: {time.perf_counter() - t0:.1f}s")

    # Show best/worst objects
    sorted_results = sorted(per_object_results, key=lambda r: r["auroc"])
    print(f"\nBottom 3 objects:")
    for r in sorted_results[:3]:
        print(f"  {r['object']}: AUROC={r['auroc']:.4f}, train={r['n_train']} samples")
    print(f"Top 3 objects:")
    for r in sorted_results[-3:]:
        print(f"  {r['object']}: AUROC={r['auroc']:.4f}, train={r['n_train']} samples")


if __name__ == "__main__":
    main()
