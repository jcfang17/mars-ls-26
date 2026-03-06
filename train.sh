#!/bin/bash
# Train all models from scratch.
#
# Full training (5-fold CV, 55 models, ~12h on single GPU):
#   bash train.sh
#
# Fast mode (1 fold only, 11 models, ~2h):
#   bash train.sh --fast
#
set -e
cd "$(dirname "$0")"

FOLD_ARG=""
if [ "$1" = "--fast" ]; then
    FOLD_ARG="--fold 0"
    echo "=== Fast mode: training fold 0 only ==="
else
    echo "=== Full training: 5-fold CV ==="
fi

# ── Step 1: CNN baselines ────────────────────────────────────────────────────
echo ""
echo ">>> Step 1/6: CNN baselines (2 seeds)"
python train_cnn.py --seed 42  --output-dir runs/cnn/convnext_tiny      $FOLD_ARG
python train_cnn.py --seed 123 --output-dir runs/cnn/convnext_tiny_s123 $FOLD_ARG

# ── Step 2: CNN CutMix + per-tile norm ───────────────────────────────────────
echo ""
echo ">>> Step 2/6: CNN CutMix + per-tile normalization"
python train_cnn.py --seed 42 --cutmix-prob 0.5 --output-dir runs/cnn/convnext_tiny_cutmix $FOLD_ARG
python train_cnn.py --seed 42 --per-tile-norm  --output-dir runs/cnn/convnext_tiny_ptn     $FOLD_ARG

# ── Step 3: Generate pseudo-labels (round 1) ─────────────────────────────────
echo ""
echo ">>> Step 3/6: Pseudo-label generation (round 1)"
python pseudo_label.py generate \
    --run-dirs runs/cnn/convnext_tiny runs/cnn/convnext_tiny_s123

# ── Step 4: Train with pseudo-labels ─────────────────────────────────────────
echo ""
echo ">>> Step 4/6: Pseudo-label training (3 variants)"
python pseudo_label.py train --seed 42  --output-dir runs/cnn/convnext_tiny_pl      $FOLD_ARG
python pseudo_label.py train --seed 123 --output-dir runs/cnn/convnext_tiny_pl_s123 $FOLD_ARG

# Round 2: regenerate with expanded teacher ensemble, retrain
python pseudo_label.py generate \
    --run-dirs runs/cnn/convnext_tiny runs/cnn/convnext_tiny_s123 \
              runs/cnn/convnext_tiny_cutmix runs/cnn/convnext_tiny_pl \
    --pseudo-dir pseudo_labels_v2
python pseudo_label.py train --seed 42 --pseudo-dir pseudo_labels_v2 \
    --output-dir runs/cnn/convnext_tiny_pl_v2 $FOLD_ARG

# ── Step 5: ViT models ──────────────────────────────────────────────────────
echo ""
echo ">>> Step 5/6: ViT gated fusion (3 seeds + band4-only)"
python train_vit.py --seed 42  --output-dir runs/vit/gated_5fold     $FOLD_ARG
python train_vit.py --seed 123 --output-dir runs/vit/gated_seed123   $FOLD_ARG
python train_vit.py --seed 456 --output-dir runs/vit/gated_seed456   $FOLD_ARG
python train_vit.py --seed 42 --channel-dropout 1.0 --output-dir runs/vit/gated_band4only $FOLD_ARG

# ── Summary ──────────────────────────────────────────────────────────────────
echo ""
echo ">>> Step 6/6: Done"
N_VIT=$(find runs/vit -name "best.pth" 2>/dev/null | wc -l)
N_CNN=$(find runs/cnn -name "best.pth" 2>/dev/null | wc -l)
echo "Trained models: ${N_VIT} ViT + ${N_CNN} CNN = $((N_VIT + N_CNN)) total"
echo "Run test.sh to generate submission."
