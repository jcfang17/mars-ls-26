"""Cross-architecture ensemble submission: ViT gated fusion + CNN models.

Usage:
    # With pre-trained weights
    python submit.py

    # With freshly trained models
    python submit.py --model-root runs
"""

import argparse
import glob
import os
import zipfile

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from scipy import ndimage

from dataset import MarsDualStreamDataset, MarsDataset
from vit_model import ViTGatedFusion
from cnn_model import build_model


# ── Ensemble configuration ───────────────────────────────────────────────────

VIT_FAMILIES = [
    "vit/gated_5fold",
    "vit/gated_seed123",
    "vit/gated_seed456",
    "vit/gated_band4only",
]

CNN_FAMILIES = [
    "cnn/convnext_tiny",
    "cnn/convnext_tiny_s123",
    "cnn/convnext_tiny_cutmix",
    "cnn/convnext_tiny_pl",
    "cnn/convnext_tiny_pl_s123",
    "cnn/convnext_tiny_pl_v2",
    "cnn/convnext_tiny_ptn",
]

CNN_FAMILY_WEIGHTS = {
    "convnext_tiny": 1.0,
    "convnext_tiny_s123": 1.0,
    "convnext_tiny_cutmix": 0.5,
    "convnext_tiny_pl": 0.5,
    "convnext_tiny_pl_s123": 0.5,
    "convnext_tiny_pl_v2": 0.5,
    "convnext_tiny_ptn": 0.5,
}

BACKBONE_PATH = "weights/backbone.pth"


# ── Model loading ────────────────────────────────────────────────────────────

def load_vit_model(checkpoint_path, backbone_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    ch_drop = ckpt.get("channel_dropout", 0.2)
    model = ViTGatedFusion(
        checkpoint_path=backbone_path, aux_chans=7, output_size=128,
        channel_dropout=ch_drop,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.eval()
    miou = ckpt.get("miou", "?")
    mode = " [band4-only]" if ch_drop >= 1.0 else ""
    print(f"  ViT: {checkpoint_path} (mIoU={miou}{mode})")
    return model


def load_cnn_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    encoder = ckpt.get("encoder", "tu-convnext_tiny")
    decoder = ckpt.get("decoder", "unet")
    per_tile = ckpt.get("per_tile_norm", False)
    model = build_model(encoder_name=encoder, in_channels=8, output_size=128,
                        decoder=decoder).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.per_tile_norm = per_tile
    model.eval()
    extra = " +ptn" if per_tile else ""
    print(f"  CNN: {checkpoint_path} (mIoU={ckpt.get('miou', '?'):.4f}, {encoder}/{decoder}{extra})")
    return model


def load_all_models(script_dir, device, model_root="weights"):
    backbone = os.path.join(script_dir, BACKBONE_PATH)

    vit_models = []
    for family in VIT_FAMILIES:
        run_dir = os.path.join(script_dir, model_root, family)
        if not os.path.isdir(run_dir):
            print(f"  SKIP (not found): {run_dir}")
            continue
        for fp in sorted(glob.glob(os.path.join(run_dir, "fold*", "best.pth"))):
            vit_models.append(load_vit_model(fp, backbone, device))

    cnn_models = []
    for family in CNN_FAMILIES:
        run_dir = os.path.join(script_dir, model_root, family)
        if not os.path.isdir(run_dir):
            print(f"  SKIP (not found): {run_dir}")
            continue
        family_name = os.path.basename(run_dir)
        for fp in sorted(glob.glob(os.path.join(run_dir, "fold*", "best.pth"))):
            m = load_cnn_model(fp, device)
            m._weight = CNN_FAMILY_WEIGHTS.get(family_name, 1.0)
            cnn_models.append(m)

    print(f"\nLoaded: {len(vit_models)} ViT + {len(cnn_models)} CNN = {len(vit_models) + len(cnn_models)} total")
    return vit_models, cnn_models


# ── TTA ──────────────────────────────────────────────────────────────────────

@torch.no_grad()
def vit_predict_tta(model, ctx, aux):
    """D4 TTA (8 augments) for ViT dual-stream model."""
    preds = []
    for k in range(4):
        for flip in (False, True):
            c = torch.rot90(ctx, k, dims=[-2, -1])
            a = torch.rot90(aux, k, dims=[-2, -1])
            if flip:
                c = c.flip(-1)
                a = a.flip(-1)
            logits = model(c, a)
            prob = torch.softmax(logits, dim=1)[:, 1:2]
            if flip:
                prob = prob.flip(-1)
            prob = torch.rot90(prob, -k, dims=[-2, -1])
            preds.append(prob)
    return torch.stack(preds).mean(dim=0)


@torch.no_grad()
def cnn_predict_tta(model, image):
    """D4 TTA (8 augments) for CNN model."""
    preds = []
    output_size = 128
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
            if prob.shape[-1] != output_size:
                prob = F.interpolate(prob, size=(output_size, output_size),
                                     mode="bilinear", align_corners=False)
            preds.append(prob)
    return torch.stack(preds).mean(dim=0)


# ── Ensemble prediction ─────────────────────────────────────────────────────

@torch.no_grad()
def cross_ensemble_predict(vit_models, cnn_models, ctx, aux, cnn_image,
                           vit_weight=1.0, cnn_weight=1.0):
    """Weighted logit averaging across ViT and CNN models."""
    eps = 1e-6
    logits_list = []
    weights = []

    for model in vit_models:
        prob = vit_predict_tta(model, ctx, aux)
        logit = torch.log(prob.clamp(eps, 1 - eps) / (1 - prob.clamp(eps, 1 - eps)))
        logits_list.append(logit)
        weights.append(vit_weight)

    for model in cnn_models:
        prob = cnn_predict_tta(model, cnn_image)
        logit = torch.log(prob.clamp(eps, 1 - eps) / (1 - prob.clamp(eps, 1 - eps)))
        logits_list.append(logit)
        w = getattr(model, '_weight', 1.0) * cnn_weight
        weights.append(w)

    stacked = torch.stack(logits_list)
    w = torch.tensor(weights, dtype=torch.float32, device=stacked.device)
    w = w.view(-1, 1, 1, 1, 1)
    w = w / w.sum()
    return torch.sigmoid((stacked * w).sum(dim=0))


# ── Post-processing ─────────────────────────────────────────────────────────

def postprocess(mask, min_blob_size=16, max_hole_size=16):
    labeled, n = ndimage.label(mask)
    for i in range(1, n + 1):
        if (labeled == i).sum() < min_blob_size:
            mask[labeled == i] = 0
    inv = 1 - mask
    labeled_inv, n_inv = ndimage.label(inv)
    for i in range(1, n_inv + 1):
        if (labeled_inv == i).sum() < max_hole_size:
            mask[labeled_inv == i] = 1
    return mask


# ── Metrics ──────────────────────────────────────────────────────────────────

def compute_metrics(preds, masks):
    preds = preds.flatten().float()
    masks = masks.flatten().float()
    tp = (preds * masks).sum()
    fp = (preds * (1 - masks)).sum()
    fn = ((1 - preds) * masks).sum()
    tn = ((1 - preds) * (1 - masks)).sum()
    iou_fg = tp / (tp + fp + fn + 1e-8)
    iou_bg = tn / (tn + fp + fn + 1e-8)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return {
        "miou": ((iou_fg + iou_bg) / 2).item(),
        "iou_fg": iou_fg.item(),
        "iou_bg": iou_bg.item(),
        "precision": precision.item(),
        "recall": recall.item(),
        "f1": f1.item(),
    }


# ── Main ─────────────────────────────────────────────────────────────────────

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Cross-architecture ensemble submission")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--model-root", default="weights",
                        help="Root dir for model checkpoints (default: weights, use 'runs' for freshly trained)")
    parser.add_argument("--test-dir", default=None,
                        help="Override test image directory (default: <data-root>/test/images)")
    parser.add_argument("--submission-dir", default="submission")
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--vit-weight", type=float, default=1.0)
    parser.add_argument("--cnn-weight", type=float, default=1.0)
    parser.add_argument("--postproc", action="store_true")
    parser.add_argument("--tune", action="store_true",
                        help="Tune threshold on val before submission")
    parser.add_argument("--img-size", type=int, default=224)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    script_dir = os.path.dirname(os.path.abspath(__file__))

    print(f"Loading models from {args.model_root}/...")
    vit_models, cnn_models = load_all_models(script_dir, device, model_root=args.model_root)

    threshold = args.threshold

    # Optional threshold tuning on val
    if args.tune:
        print("\nTuning threshold on val...")
        vit_val = MarsDualStreamDataset(
            os.path.join(args.data_root, "val", "images"),
            os.path.join(args.data_root, "val", "masks"), img_size=224,
        )
        cnn_val = MarsDataset(
            os.path.join(args.data_root, "val", "images"),
            os.path.join(args.data_root, "val", "masks"), img_size=args.img_size,
        )

        all_probs, all_masks = [], []
        for i in range(len(vit_val)):
            vit_batch = vit_val[i]
            cnn_batch = cnn_val[i]
            ctx = vit_batch["ctx"].unsqueeze(0).to(device)
            aux = vit_batch["aux"].unsqueeze(0).to(device)
            cnn_image = cnn_batch["image"].unsqueeze(0).to(device)
            mask = vit_batch["mask"].unsqueeze(0)

            prob = cross_ensemble_predict(
                vit_models, cnn_models, ctx, aux, cnn_image,
                vit_weight=args.vit_weight, cnn_weight=args.cnn_weight,
            )
            all_probs.append(prob.cpu())
            all_masks.append(mask)

        all_probs = torch.cat(all_probs)
        all_masks = torch.cat(all_masks)

        best_t, best_miou = 0.5, 0.0
        for t in np.arange(0.30, 0.71, 0.02):
            preds = (all_probs > t).float()
            m = compute_metrics(preds, all_masks)
            if m["miou"] > best_miou:
                best_miou = m["miou"]
                best_t = float(t)
        threshold = best_t
        print(f"Best: t={threshold:.2f}, mIoU={best_miou:.4f}")

    # Generate submission
    test_image_dir = args.test_dir or os.path.join(args.data_root, "test", "images")
    print(f"\nGenerating submission from: {test_image_dir}")
    print(f"Threshold: {threshold:.2f}, Postproc: {args.postproc}")

    vit_test = MarsDualStreamDataset(test_image_dir, mask_dir=None, img_size=224)
    cnn_test = MarsDataset(test_image_dir, mask_dir=None, img_size=args.img_size)

    os.makedirs(args.submission_dir, exist_ok=True)

    for i in range(len(vit_test)):
        vit_batch = vit_test[i]
        cnn_batch = cnn_test[i]
        ctx = vit_batch["ctx"].unsqueeze(0).to(device)
        aux = vit_batch["aux"].unsqueeze(0).to(device)
        cnn_image = cnn_batch["image"].unsqueeze(0).to(device)
        fname = vit_batch["filename"]

        prob = cross_ensemble_predict(
            vit_models, cnn_models, ctx, aux, cnn_image,
            vit_weight=args.vit_weight, cnn_weight=args.cnn_weight,
        )
        pred = (prob > threshold).squeeze().byte().cpu().numpy()

        if args.postproc:
            pred = postprocess(pred)

        orig_path = os.path.join(test_image_dir, fname)
        with rasterio.open(orig_path) as src:
            profile = src.profile.copy()
        profile.update(count=1, dtype="uint8", compress="lzw")
        with rasterio.open(os.path.join(args.submission_dir, fname), "w", **profile) as dst:
            dst.write(pred, 1)

        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(vit_test)}")

    print(f"Submission written to {args.submission_dir}/ ({len(vit_test)} files)")

    zip_path = args.submission_dir + ".zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(os.listdir(args.submission_dir)):
            if f.endswith(".tif"):
                zf.write(os.path.join(args.submission_dir, f), f)
    print(f"Zipped: {zip_path}")


if __name__ == "__main__":
    main()
