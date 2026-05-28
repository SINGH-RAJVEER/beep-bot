#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# Ensure CUDA is visible
echo "=== GPU Check ==="
uv run python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0)}') if torch.cuda.is_available() else print('WARNING: No GPU detected!')"

# Step 1: Prepare dataset (if not already done)
if [ ! -d "data/processed" ]; then
    echo "=== Preparing dataset ==="
    uv run python data/prepare_dataset.py
fi

# Step 2: Train
echo "=== Starting training ==="
CUDA_VISIBLE_DEVICES=0 uv run python -m slm.train --config configs/train_config.yaml
