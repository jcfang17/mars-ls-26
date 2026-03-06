"""Train CNN segmentation model with 5-fold CV.

Supports baseline, CutMix, and per-tile normalization variants.

Usage:
    # Baseline
    python train_cnn.py --seed 42 --output-dir runs/cnn/convnext_tiny

    # CutMix
    python train_cnn.py --seed 42 --cutmix-prob 0.5 --output-dir runs/cnn/convnext_tiny_cutmix

    # Per-tile DEM normalization
    python train_cnn.py --seed 42 --per-tile-norm --output-dir runs/cnn/convnext_tiny_ptn

    # Different seed for diversity
    python train_cnn.py --seed 123 --output-dir runs/cnn/convnext_tiny_s123
"""

import argparse
import glob
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.model_selection import StratifiedKFold

from cnn_model import build_model
from losses import combined_loss_2class
from utils import (set_seed, compute_metrics, WarmupCosineScheduler,
                   get_fg_labels, make_cnn_dataset, get_train_transform,
                   get_val_transform, collect_paths)


def cutmix_data(images, masks, alpha=1.0):
    B, C, H, W = images.shape
    indices = torch.randperm(B, device=images.device)
    lam = np.random.beta(alpha, alpha)
    cut_ratio = np.sqrt(1.0 - lam)
    cut_h = int(H * cut_ratio)
    cut_w = int(W * cut_ratio)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    x1 = max(0, cx - cut_w // 2)
    y1 = max(0, cy - cut_h // 2)
    x2 = min(W, cx + cut_w // 2)
    y2 = min(H, cy + cut_h // 2)
    mixed_images = images.clone()
    mixed_masks = masks.clone()
    mixed_images[:, :, y1:y2, x1:x2] = images[indices, :, y1:y2, x1:x2]
    mixed_masks[:, :, y1:y2, x1:x2] = masks[indices, :, y1:y2, x1:x2]
    return mixed_images, mixed_masks


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_masks = [], []
    for batch in loader:
        image = batch["image"].to(device)
        masks = batch["mask"]
        logits = model(image)
        preds = logits.argmax(dim=1, keepdim=True).float().cpu()
        all_preds.append(preds)
        all_masks.append(masks)
    return compute_metrics(torch.cat(all_preds), torch.cat(all_masks))


def train_fold(args, fold_idx, train_indices, val_indices,
               all_image_paths, all_mask_paths, all_fg_ratios):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = make_cnn_dataset(
        [all_image_paths[i] for i in train_indices],
        [all_mask_paths[i] for i in train_indices],
        img_size=args.img_size, transform=get_train_transform(),
        per_tile_norm=args.per_tile_norm,
    )
    val_ds = make_cnn_dataset(
        [all_image_paths[i] for i in val_indices],
        [all_mask_paths[i] for i in val_indices],
        img_size=args.img_size, transform=get_val_transform(),
        per_tile_norm=args.per_tile_norm,
    )

    print(f"\n=== Fold {fold_idx + 1} === Train: {len(train_ds)}, Val: {len(val_ds)}")

    train_fg = np.array([all_fg_ratios[i] for i in train_indices])
    sample_weights = 1.0 + 2.0 * train_fg
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                              num_workers=args.workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True)

    model = build_model(
        encoder_name=args.encoder, in_channels=8,
        output_size=128, decoder=args.decoder,
    ).to(device)

    encoder_params = list(model.unet.encoder.parameters())
    decoder_params = [p for n, p in model.named_parameters() if "encoder" not in n]
    param_groups = [
        {"params": decoder_params, "lr": args.lr},
        {"params": encoder_params, "lr": args.lr * args.encoder_lr_scale},
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    scheduler = WarmupCosineScheduler(optimizer, args.warmup_epochs, args.epochs)

    fold_dir = os.path.join(args.output_dir, f"fold{fold_idx}")
    os.makedirs(fold_dir, exist_ok=True)
    best_miou = 0.0

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        t0 = time.time()
        for batch in train_loader:
            image = batch["image"].to(device)
            masks = batch["mask"].to(device)

            if args.cutmix_prob > 0 and random.random() < args.cutmix_prob:
                image, masks = cutmix_data(image, masks, alpha=args.cutmix_alpha)

            logits = model(image)
            loss = combined_loss_2class(logits, masks)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step(epoch)
        avg_loss = total_loss / len(train_loader)
        elapsed = time.time() - t0

        metrics = evaluate(model, val_loader, device)
        lr_now = optimizer.param_groups[-1]["lr"]
        print(
            f"[F{fold_idx + 1}] Epoch {epoch + 1:03d}/{args.epochs} | "
            f"loss={avg_loss:.4f} | val_mIoU={metrics['miou']:.4f} | "
            f"val_f1={metrics['f1']:.4f} | lr={lr_now:.2e} | {elapsed:.1f}s"
        )

        if metrics["miou"] > best_miou:
            best_miou = metrics["miou"]
            torch.save(
                {"epoch": epoch + 1, "state_dict": model.state_dict(), "miou": best_miou,
                 "encoder": args.encoder, "decoder": args.decoder,
                 "per_tile_norm": args.per_tile_norm},
                os.path.join(fold_dir, "best.pth"),
            )
            print(f"  -> Saved best (mIoU={best_miou:.4f})")

    print(f"[F{fold_idx + 1}] Best val mIoU: {best_miou:.4f}")
    return best_miou


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--encoder", default="tu-convnext_tiny")
    parser.add_argument("--decoder", default="unet",
                        choices=["unet", "unetpp", "manet", "deeplabv3p"])
    parser.add_argument("--output-dir", default="runs/cnn/convnext_tiny")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--encoder-lr-scale", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-tile-norm", action="store_true")
    parser.add_argument("--cutmix-prob", type=float, default=0.0)
    parser.add_argument("--cutmix-alpha", type=float, default=1.0)
    args = parser.parse_args()

    set_seed(args.seed)
    all_images, all_masks = collect_paths(args.data_root)
    labels, fg_ratios = get_fg_labels(args.data_root)

    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=42)
    folds = list(skf.split(np.arange(len(all_images)), labels))

    os.makedirs(args.output_dir, exist_ok=True)
    results = []

    folds_to_train = [args.fold] if args.fold is not None else range(len(folds))
    for fold_idx in folds_to_train:
        train_idx, val_idx = folds[fold_idx]
        miou = train_fold(args, fold_idx, train_idx, val_idx,
                          all_images, all_masks, fg_ratios)
        results.append(miou)

    print(f"\n=== Results ===")
    for i, m in enumerate(results):
        print(f"  Fold {i + 1}: mIoU={m:.4f}")
    print(f"  Mean: {np.mean(results):.4f}")


if __name__ == "__main__":
    main()
