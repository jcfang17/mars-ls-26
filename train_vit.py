"""Train dual-stem ViT with gated fusion, 5-fold CV.

Usage:
    # Standard (channel_dropout=0.2)
    python train_vit.py --seed 42 --output-dir runs/vit/gated_5fold

    # Band4-only mode (channel_dropout=1.0)
    python train_vit.py --seed 42 --channel-dropout 1.0 --output-dir runs/vit/gated_band4only

    # Different seed
    python train_vit.py --seed 123 --output-dir runs/vit/gated_seed123
"""

import argparse
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.model_selection import StratifiedKFold

from vit_model import ViTGatedFusion
from losses import combined_loss_2class
from utils import (set_seed, compute_metrics, WarmupCosineScheduler,
                   get_fg_labels, make_vit_dataset, get_train_transform,
                   get_val_transform, collect_paths)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_masks = [], []
    for batch in loader:
        ctx = batch["ctx"].to(device)
        aux = batch["aux"].to(device)
        masks = batch["mask"]
        logits = model(ctx, aux)
        preds = logits.argmax(dim=1, keepdim=True).float().cpu()
        all_preds.append(preds)
        all_masks.append(masks)
    return compute_metrics(torch.cat(all_preds), torch.cat(all_masks))


def train_fold(args, fold_idx, train_indices, val_indices,
               all_image_paths, all_mask_paths, all_fg_ratios):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = make_vit_dataset(
        [all_image_paths[i] for i in train_indices],
        [all_mask_paths[i] for i in train_indices],
        img_size=224, transform=get_train_transform(),
    )
    val_ds = make_vit_dataset(
        [all_image_paths[i] for i in val_indices],
        [all_mask_paths[i] for i in val_indices],
        img_size=224, transform=get_val_transform(),
    )

    print(f"\n=== Fold {fold_idx + 1} === Train: {len(train_ds)}, Val: {len(val_ds)}")

    train_fg = np.array([all_fg_ratios[i] for i in train_indices])
    sample_weights = 1.0 + 2.0 * train_fg
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                              num_workers=args.workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True)

    model = ViTGatedFusion(
        checkpoint_path=args.backbone, aux_chans=7, output_size=128,
        drop_path_rate=args.drop_path, channel_dropout=args.channel_dropout,
    ).to(device)

    backbone_params = list(model.backbone.parameters())
    aux_embed_params = list(model.aux_patch_embed.parameters())
    fusion_params = list(model.fusion.parameters())
    decoder_params = [p for n, p in model.named_parameters()
                      if not any(n.startswith(k) for k in ("backbone", "aux_patch_embed", "fusion"))]
    param_groups = [
        {"params": decoder_params, "lr": args.lr},
        {"params": fusion_params, "lr": args.lr},
        {"params": aux_embed_params, "lr": args.lr * args.backbone_lr_scale * 2},
        {"params": backbone_params, "lr": args.lr * args.backbone_lr_scale},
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
            ctx = batch["ctx"].to(device)
            aux_input = batch["aux"].to(device)
            masks = batch["mask"].to(device)

            logits = model(ctx, aux_input)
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
                 "channel_dropout": args.channel_dropout},
                os.path.join(fold_dir, "best.pth"),
            )
            print(f"  -> Saved best (mIoU={best_miou:.4f})")

    print(f"[F{fold_idx + 1}] Best val mIoU: {best_miou:.4f}")
    return best_miou


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--backbone", default="weights/backbone.pth")
    parser.add_argument("--output-dir", default="runs/vit/gated_5fold")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr-scale", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--drop-path", type=float, default=0.1)
    parser.add_argument("--channel-dropout", type=float, default=0.2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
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
