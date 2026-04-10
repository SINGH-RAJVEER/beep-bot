#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

ADAPTER_PATH="${1:-output/bart-detox-childfriendly/final_adapter}"

echo "=== Evaluating adapter: $ADAPTER_PATH ==="
CUDA_VISIBLE_DEVICES=0 uv run python -m slm.evaluate \
    --adapter "$ADAPTER_PATH" \
    --data data/processed \
    --dict data/euphemism_dict.json \
    --split test
