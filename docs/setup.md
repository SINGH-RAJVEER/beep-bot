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

# Download the large ONNX and model artifacts tracked by Git LFS
git lfs install --local
git lfs pull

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

Run the full development environment with `just dev` or `devenv up`. It starts
both supervised processes:

- `web` on `http://localhost:3000`, serving the application and local ONNX assets.
- `compiler` on `http://localhost:8000`, loading the PyTorch model and serving
  the optional FastAPI endpoints.

The web process does not depend on the compiler process. When a WebGPU-capable
browser opens the web application, `Chat` preloads the FP16 ONNX model from
`/models/beepbot`; Transformers.js dispatches it to ONNX Runtime Web's WebGPU
execution provider. If WebGPU is absent, model-session creation fails, or an
inference call fails, the client automatically loads the FP32 bundle from
`/models/beepbot-wasm` through ONNX Runtime Web's WASM execution provider. This
browser-owned GPU context cannot be preloaded by devenv or the FastAPI process.

## Browser Model Export

The web application runs the merged BART model locally through ONNX Runtime Web with the WebGPU execution provider. Export it after training or whenever the adapter changes:

```bash
bun run export:onnx
```

The command merges the LoRA adapter and exports two model bundles with their
tokenizers and safety dictionaries:

- `apps/web/public/models/beepbot/onnx`: FP16 graphs for the WebGPU path.
- `apps/web/public/models/beepbot-wasm/onnx`: FP32 graphs for the WASM fallback.

The separate FP32 fallback is required because the WASM path receives float32
decoder tensors. Git LFS tracks the large ONNX graph files. No compiler API is
used for browser inference.

If the browser reports `protobuf parsing failed`, the ONNX files are Git LFS
pointers rather than model files. Run `git lfs pull`, restart `just dev`, and
hard-reload the page. Valid model files are hundreds of megabytes; a pointer
file is only a few lines long. BeepBot does not persist model responses in the
browser Cache API, so subsequent loads use the hydrated files.

Run the browser application after exporting with `just dev`, `devenv up`, or
`bun run dev`. The first browser visit selects WebGPU when available, otherwise
it loads the WASM model.

## Just Commands

The root `Justfile` provides short aliases for the common workspace operations:

```bash
just install       # Hydrate Git LFS artifacts and install dependencies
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
