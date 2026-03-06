#!/bin/bash
# Generate submission from trained models.
#
# Using freshly trained models (after train.sh):
#   bash test.sh
#
# Using pre-trained weights:
#   bash test.sh --pretrained
#
set -e
cd "$(dirname "$0")"

MODEL_ROOT="runs"
if [ "$1" = "--pretrained" ]; then
    MODEL_ROOT="weights"
    echo "=== Using pre-trained weights ==="
else
    echo "=== Using trained models from runs/ ==="
fi

python submit.py \
    --model-root "$MODEL_ROOT" \
    --threshold 0.50 \
    --submission-dir submission

echo ""
echo "Output: submission/ and submission.zip"
