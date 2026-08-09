# Setup Guide

## Requirements

- Python >= 3.10
- Bun >= 1.3
- [devenv](https://devenv.sh/) for the development shell
- NVIDIA GPU with CUDA support (tested on RTX 4060 8GB)
- [uv](https://docs.astral.sh/uv/) package manager
- ~5GB disk space (model downloads + dataset + checkpoints)

## Installation

```bash
# Clone the project
cd /path/to/beepbot

# Enter the reproducible development environment
devenv shell

# Install the web workspace and Nx dependencies
bun install

# Install compiler dependencies (including dev/test)
cd apps/compiler
uv sync --extra dev
cd ../..

# Verify GPU is detected
cd apps/compiler
uv run python -c "import torch; print(torch.cuda.get_device_name(0))"
# Expected: NVIDIA GeForce RTX 4060
cd ../..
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

The project requires CUDA-enabled PyTorch. `uv sync --extra dev` will install the correct version from `apps/compiler/pyproject.toml`. Verify:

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
# Python compiler tests through Nx
bun run test

# Web lint through Nx
bun run lint
```

Tests are pure unit tests that don't require a GPU or trained model.

## Nx Targets

Nx is the monorepo task runner. The `web` project delegates to Bun scripts, while the `compiler` project delegates to uv commands.

```bash
bun run dev                 # nx run web:dev
bun run compiler:dev        # nx run compiler:dev
bun run build               # nx run web:build
bun run lint                # nx run web:lint (Biome)
bun run format              # nx run web:format (Biome)
bun run test                # nx run compiler:test (uv run --extra dev pytest)
bunx nx graph               # Open the project graph
```

Run the web application with `devenv up`. The development environment starts the Bun server, which serves the ONNX model assets directly to the browser.

## Browser Model Export

The web application runs the merged BART model locally through ONNX Runtime Web with the WebGPU execution provider. Export it after training or whenever the adapter changes:

```bash
bun run export:onnx
```

The command merges the LoRA adapter, exports the FP16 encoder and merged decoder graphs to `apps/web/public/models/beepbot/onnx`, and copies the tokenizer and euphemism dictionary alongside them. Git LFS tracks the large ONNX graph files. The exported model requires a WebGPU-capable browser; no compiler API is used for browser inference.

Run the browser application after exporting with `devenv up` or `bun run dev`.

## Just Commands

The root `Justfile` provides short aliases for the common workspace operations:

```bash
just install       # Install Bun and compiler dependencies
just dev           # Start the full devenv
just export-onnx   # Export the merged model for browser inference
just build         # Build the web application
just lint          # Run Biome checks
just format        # Format web sources with tabs
just test          # Run compiler tests
just check         # Run formatting, lint, build, and tests
```

## Troubleshooting

### "No module named 'torch'"
Run `uv sync` to install dependencies into the project venv.

### CUDA out of memory
Reduce `per_device_train_batch_size` in `configs/train_config.yaml` (try 8 instead of 16). Gradient checkpointing is already enabled by default.

### Dataset download fails
The dataset preparation downloads from HuggingFace Hub. Ensure you have internet access. If `textdetox/multilingual_paradetox` fails, the script will continue with `s-nlp/paradetox` only.
