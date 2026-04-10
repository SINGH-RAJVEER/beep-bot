# Setup Guide

## Requirements

- Python >= 3.10
- NVIDIA GPU with CUDA support (tested on RTX 4060 8GB)
- [uv](https://docs.astral.sh/uv/) package manager
- ~5GB disk space (model downloads + dataset + checkpoints)

## Installation

```bash
# Clone the project
cd /path/to/SLM

# Install all dependencies (including dev/test)
uv sync

# Verify GPU is detected
uv run python -c "import torch; print(torch.cuda.get_device_name(0))"
# Expected: NVIDIA GeForce RTX 4060
```

## Dependencies

### Core
| Package | Version | Purpose |
|---------|---------|---------|
| torch | >= 2.2.0 | PyTorch with CUDA |
| transformers | >= 4.40.0 | BART model + Seq2SeqTrainer |
| peft | >= 0.10.0 | LoRA adapter implementation |
| datasets | >= 2.19.0 | HuggingFace dataset loading/saving |
| accelerate | >= 0.30.0 | GPU training utilities |
| sentence-transformers | >= 2.7.0 | Semantic similarity evaluation |
| sentencepiece | >= 0.2.0 | Tokenizer support |
| pyyaml | >= 6.0 | Config file parsing |

### Dev
| Package | Version | Purpose |
|---------|---------|---------|
| pytest | >= 8.0 | Unit testing |

## CUDA / GPU Setup

The project requires CUDA-enabled PyTorch. `uv sync` will install the correct version from pyproject.toml. Verify:

```bash
uv run python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'CUDA version: {torch.version.cuda}')
print(f'GPU: {torch.cuda.get_device_name(0)}')
print(f'VRAM: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB')
"
```

If CUDA is not detected:
1. Ensure NVIDIA drivers are installed: `nvidia-smi`
2. Check that PyTorch was installed with CUDA support (not CPU-only)
3. On NixOS, ensure CUDA packages are available in your environment

## Running Tests

```bash
uv run pytest tests/ -v
```

Tests are pure unit tests that don't require a GPU or trained model.

## Troubleshooting

### "No module named 'torch'"
Run `uv sync` to install dependencies into the project venv.

### CUDA out of memory
Reduce `per_device_train_batch_size` in `configs/train_config.yaml` (try 8 instead of 16). Gradient checkpointing is already enabled by default.

### Dataset download fails
The dataset preparation downloads from HuggingFace Hub. Ensure you have internet access. If `textdetox/multilingual_paradetox` fails, the script will continue with `s-nlp/paradetox` only.
