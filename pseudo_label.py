"""Pseudo-labeling pipeline: generate labels on test set, retrain with expanded data.

Usage:
    # Step 1: Generate pseudo-labels using trained CNN models
    python pseudo_label.py generate \
        --run-dirs runs/cnn/convnext_tiny runs/cnn/convnext_tiny_s123

    # Step 2: Train with pseudo-labels
    python pseudo_label.py train --output-dir runs/cnn/convnext_tiny_pl
"""

import argparse
import glob
import os
import time

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.model_selection import StratifiedKFold

from dataset import MarsDataset, BAND_MEANS, BAND_STDS, NODATA_THRESH
from cnn_model import build_model
from losses import combined_loss_with_conf
from utils import (set_seed, compute_metrics, WarmupCosineScheduler,
                   get_fg_labels, make_cnn_dataset, get_train_transform,
                   get_val_transform, collect_paths)


# ── CNN TTA + model loading (for pseudo-label generation) ───────────────────

@torch.no_grad()
def predict_with_tta(model, image):
    preds = []
    for k in range(4):
        for flip in (False, True):
            x = torch.rot90(image, k, dims=[-2, -1])
            if flip:
                x = x.flip(-1)
            logits = model(x)
            prob = torch.softmax(logits, dim=1)[:, 1:2]
            if flip:
                prob = prob.flip(-1)
            prob = torch.rot90(prob, -k, dims=[-2, -1])
            if prob.shape[-1] != 128:
                prob = F.interpolate(prob, size=(128, 128),
                                     mode="bilinear", align_corners=False)
            preds.append(prob)
    return torch.stack(preds).mean(dim=0)


def load_cnn_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    encoder = ckpt.get("encoder", "tu-convnext_tiny")
    decoder = ckpt.get("decoder", "unet")
    model = build_model(encoder_name=encoder, in_channels=8, output_size=128,
                        decoder=decoder).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"  {checkpoint_path} (mIoU={ckpt.get('miou', '?'):.4f})")
    return model


def load_all_models(run_dirs, device):
    models = []
    for run_dir in run_dirs:
        if not os.path.isdir(run_dir):
            continue
        for fp in sorted(glob.glob(os.path.join(run_dir, "fold*", "best.pth"))):
            models.append(load_cnn_model(fp, device))
    return models


@torch.no_grad()
def predict_ensemble(models, image):
    eps = 1e-6
    logits_list = []
    for model in models:
        prob = predict_with_tta(model, image)
        logit = torch.log(prob.clamp(eps, 1 - eps) / (1 - prob.clamp(eps, 1 - eps)))
        logits_list.append(logit)
    return torch.sigmoid(torch.stack(logits_list).mean(dim=0))


# ── Generate pseudo-labels ──────────────────────────────────────────────────

@torch.no_grad()
def generate_pseudo_labels(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_all_models(args.run_dirs, device)
    print(f"Loaded {len(models)} models for pseudo-labeling")

    test_ds = MarsDataset(
        os.path.join(args.data_root, "test", "images"),
        mask_dir=None, img_size=args.img_size,
    )

    prob_dir = os.path.join(args.pseudo_dir, "probs")
    mask_dir = os.path.join(args.pseudo_dir, "masks")
    os.makedirs(prob_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)

    for idx in range(len(test_ds)):
        batch = test_ds[idx]
        image = batch["image"].unsqueeze(0).to(device)
        fname = batch["filename"]

        prob = predict_ensemble(models, image)
        prob_np = prob.squeeze().cpu().numpy()

        np.save(os.path.join(prob_dir, fname.replace(".tif", ".npy")), prob_np)

        hard_mask = (prob_np > 0.5).astype(np.uint8)
        orig_path = os.path.join(args.data_root, "test", "images", fname)
        with rasterio.open(orig_path) as src:
            profile = src.profile.copy()
        profile.update(count=1, dtype="uint8", compress="lzw")
        with rasterio.open(os.path.join(mask_dir, fname), "w", **profile) as dst:
            dst.write(hard_mask, 1)

        if (idx + 1) % 20 == 0:
            print(f"  {idx + 1}/{len(test_ds)}")

    print(f"Pseudo-labels saved to {args.pseudo_dir}/ ({len(test_ds)} images)")


# ── PseudoLabel dataset ─────────────────────────────────────────────────────

class PseudoLabelDataset(torch.utils.data.Dataset):
    def __init__(self, real_image_paths, real_mask_paths, pseudo_image_paths,
                 pseudo_prob_paths, img_size=224, transform=None,
                 conf_threshold=0.85, per_tile_norm=False):
        self.real_images = list(real_image_paths)
        self.real_masks = list(real_mask_paths)
        self.pseudo_images = list(pseudo_image_paths)
        self.pseudo_probs = list(pseudo_prob_paths)
        self.img_size = img_size
        self.transform = transform
        self.conf_threshold = conf_threshold
        self.per_tile_norm = per_tile_norm
        self.means = np.array(BAND_MEANS, dtype=np.float32)
        self.stds = np.array(BAND_STDS, dtype=np.float32)
        self.n_real = len(self.real_images)

    def __len__(self):
        return self.n_real + len(self.pseudo_images)

    def _load_image(self, img_path):
        with rasterio.open(img_path) as src:
            raw = src.read().astype(np.float32)
        valid_mask = (raw[1] > NODATA_THRESH).astype(np.float32)
        for b in range(7):
            bad = raw[b] < NODATA_THRESH
            if bad.any():
                raw[b][bad] = self.means[b]
        for b in range(7):
            if self.per_tile_norm and b in {1, 2}:
                valid = valid_mask > 0.5
                if valid.any():
                    tile_mean = raw[b][valid].mean()
                    tile_std = raw[b][valid].std() + 1e-6
                else:
                    tile_mean, tile_std = self.means[b], self.stds[b]
                raw[b] = (raw[b] - tile_mean) / tile_std
            else:
                raw[b] = (raw[b] - self.means[b]) / self.stds[b]
        return np.concatenate([raw, valid_mask[None]], axis=0)

    def __getitem__(self, idx):
        if idx < self.n_real:
            img_path = self.real_images[idx]
            image = self._load_image(img_path)
            with rasterio.open(self.real_masks[idx]) as src:
                mask = src.read(1).astype(np.float32)
            conf_mask = np.ones_like(mask)
        else:
            pidx = idx - self.n_real
            img_path = self.pseudo_images[pidx]
            image = self._load_image(img_path)
            prob = np.load(self.pseudo_probs[pidx])
            mask = (prob > 0.5).astype(np.float32)
            conf_mask = ((prob > self.conf_threshold) |
                        (prob < (1 - self.conf_threshold))).astype(np.float32)

        image_hwc = image.transpose(1, 2, 0)
        if self.transform is not None:
            aug = self.transform(image=image_hwc, mask=mask,
                                 extra_masks=[conf_mask])
            image_hwc = aug["image"]
            mask = aug["mask"]
            conf_mask = aug["extra_masks"][0]

        image = image_hwc.transpose(2, 0, 1).copy()
        if self.img_size != 128:
            image_tensor = torch.from_numpy(image).unsqueeze(0)
            image_tensor = F.interpolate(
                image_tensor, size=(self.img_size, self.img_size),
                mode="bilinear", align_corners=False,
            ).squeeze(0)
        else:
            image_tensor = torch.from_numpy(image)

        return {
            "image": image_tensor,
            "mask": torch.from_numpy(mask.copy()).unsqueeze(0),
            "conf_mask": torch.from_numpy(conf_mask.copy()).unsqueeze(0),
            "filename": os.path.basename(img_path),
        }


# ── Train with pseudo-labels ────────────────────────────────────────────────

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


def train_with_pseudo(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_images, all_masks = collect_paths(args.data_root)
    labels, fg_ratios = get_fg_labels(args.data_root)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(np.arange(len(all_images)), labels))

    pseudo_images = sorted(glob.glob(os.path.join(args.data_root, "test", "images", "*.tif")))
    pseudo_probs = [os.path.join(args.pseudo_dir, "probs",
                    os.path.basename(f).replace(".tif", ".npy"))
                    for f in pseudo_images]

    os.makedirs(args.output_dir, exist_ok=True)
    results = []

    folds_to_train = [args.fold] if args.fold is not None else range(5)
    for fold_idx in folds_to_train:
        train_idx, val_idx = folds[fold_idx]

        val_ds = make_cnn_dataset(
            [all_images[i] for i in val_idx],
            [all_masks[i] for i in val_idx],
            img_size=args.img_size, transform=get_val_transform(),
            per_tile_norm=args.per_tile_norm,
        )
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                               num_workers=0, pin_memory=True)

        real_train_imgs = [all_images[i] for i in train_idx]
        real_train_masks = [all_masks[i] for i in train_idx]

        train_ds = PseudoLabelDataset(
            real_train_imgs, real_train_masks,
            pseudo_images, pseudo_probs,
            img_size=args.img_size, transform=get_train_transform(),
            conf_threshold=args.conf_threshold,
            per_tile_norm=args.per_tile_norm,
        )

        sample_weights = []
        for i in train_idx:
            sample_weights.append(1.0 + 2.0 * fg_ratios[i])
        for _ in pseudo_images:
            sample_weights.append(args.pseudo_weight)
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds),
                                       replacement=True)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                                 num_workers=0, pin_memory=True, drop_last=True)

        print(f"\n=== Fold {fold_idx + 1} === Real: {len(real_train_imgs)}, "
              f"Pseudo: {len(pseudo_images)}, Val: {len(val_ds)}")

        model = build_model(
            encoder_name=args.encoder, in_channels=8, output_size=128,
            decoder=args.decoder,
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
                conf = batch["conf_mask"].to(device)
                logits = model(image)
                loss = combined_loss_with_conf(logits, masks, conf)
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
                    {"epoch": epoch + 1, "state_dict": model.state_dict(),
                     "miou": best_miou, "encoder": args.encoder,
                     "decoder": args.decoder, "per_tile_norm": args.per_tile_norm},
                    os.path.join(fold_dir, "best.pth"),
                )
                print(f"  -> Saved best (mIoU={best_miou:.4f})")

        print(f"[F{fold_idx + 1}] Best val mIoU: {best_miou:.4f}")
        results.append(best_miou)

    if results:
        print(f"\n=== Results ===")
        for i, m in enumerate(results):
            print(f"  Fold {i + 1}: mIoU={m:.4f}")
        print(f"  Mean: {np.mean(results):.4f}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")

    gen = sub.add_parser("generate")
    gen.add_argument("--data-root", default="data")
    gen.add_argument("--run-dirs", nargs="+",
                     default=["runs/cnn/convnext_tiny", "runs/cnn/convnext_tiny_s123"])
    gen.add_argument("--pseudo-dir", default="pseudo_labels")
    gen.add_argument("--img-size", type=int, default=224)

    tr = sub.add_parser("train")
    tr.add_argument("--data-root", default="data")
    tr.add_argument("--pseudo-dir", default="pseudo_labels")
    tr.add_argument("--encoder", default="tu-convnext_tiny")
    tr.add_argument("--decoder", default="unet")
    tr.add_argument("--output-dir", default="runs/cnn/convnext_tiny_pl")
    tr.add_argument("--epochs", type=int, default=60)
    tr.add_argument("--batch-size", type=int, default=16)
    tr.add_argument("--img-size", type=int, default=224)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--encoder-lr-scale", type=float, default=0.1)
    tr.add_argument("--weight-decay", type=float, default=1e-4)
    tr.add_argument("--warmup-epochs", type=int, default=5)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--fold", type=int, default=None)
    tr.add_argument("--conf-threshold", type=float, default=0.85)
    tr.add_argument("--pseudo-weight", type=float, default=0.5)
    tr.add_argument("--per-tile-norm", action="store_true")

    args = parser.parse_args()
    if args.command == "generate":
        generate_pseudo_labels(args)
    elif args.command == "train":
        train_with_pseudo(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
