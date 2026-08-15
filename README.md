# BeepBot: Child-Friendly Text Detoxification

A small language model that rewrites toxic/profane text into child-friendly alternatives while preserving the original meaning.

## What It Does

| Input | Output |
|-------|--------|
| "this is fucking great" | "this is freaking great" |
| "what an asshole" | "what a meanie" |
| "that's bullshit" | "that's baloney" |
| "shut up you idiot" | "hush you silly goose" |

The model learns to rephrase naturally (not just word-swap), and a deterministic post-processor guarantees no profanity slips through.

## Architecture

- **Base model**: BART-base (139M params) -- small enough for consumer GPUs
- **Fine-tuning**: LoRA adapters (~1.5M trainable params, ~1.1% of total)
- **Data**: ParaDetox dataset + 3-pass child-friendly augmentation
- **Safety net**: Regex-based euphemism post-processor catches any model leakage
- **Hardware**: Trained on RTX 4060 (8GB VRAM) with FP16 + gradient checkpointing

## Documentation

| Document | Description |
|----------|-------------|
| [Architecture](docs/architecture.md) | System design, model choice, augmentation strategy |
| [Setup](docs/setup.md) | Environment setup, Nx targets, and dependency installation |
| [Training](docs/training.md) | Training pipeline, config options, GPU optimization |
| [Evaluation](docs/evaluation.md) | Metrics definitions, targets, and how to interpret results |
| [Usage](docs/usage.md) | Inference API, interactive mode, batch processing |
| [Data](docs/data.md) | Dataset preparation, augmentation passes, euphemism dictionary |

## Monorepo Commands

The workspace uses Nx to orchestrate the TypeScript web app and Python compiler while keeping Bun and uv as their native package managers.

```bash
# Install web and Nx dependencies
bun install

# Hydrate large model artifacts before running browser inference
git lfs pull

# Start the web app
bun run dev

# Start the compiler API
bun run compiler:dev

# Build, lint, or test individual projects
bun run build
bun run lint
bun run format
bun run test

# Inspect the Nx project graph
bun run graph
```

For local WebGPU inference, export the model once with `bun run export:onnx`,
then run `just dev`. Devenv starts the web server and optional compiler API;
opening the web app loads the ONNX model into the browser's WebGPU context.

## Project Structure

```
beepbot/
  apps/
    web/                    # Browser application and local ONNX inference
    compiler/               # Python application: API, training, and evaluation
      src/slm/              # Installable Python package
      scripts/              # Workflow entry points
      configs/              # Training configuration
      data/                 # Dataset and safety dictionary
      tests/                # Compiler tests
  output/                   # Model artifacts and trained adapters
  docs/                     # Technical and project documentation
  nx.json                   # Nx task defaults
  package.json              # Workspace scripts and Nx dependency
  devenv.nix                # Full-stack development environment
```

The repository follows the conventional polyglot monorepo split: deployable
applications live under `apps/`, while the Python importable code uses the
PyPA-recommended `src/` layout. The browser and Python paths are intentionally
separate because browser inference does not depend on the API.
