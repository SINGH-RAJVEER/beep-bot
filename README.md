# BeepBot: Child-Friendly Text Detoxification

A small language model that rewrites toxic/profane text into child-friendly alternatives while preserving the original meaning.

## What It Does

| Input | Output |
|-------|--------|
| "this is fucking great" | "this is freaking great" |
| "what an asshole" | "what a meanie" |
| "that's bullshit" | "that's baloney" |
| "shut up you idiot" | "hush you silly goose" |

The model can rephrase whole sentences. A deterministic post-processor catches known dictionary terms that remain; it does not catch all profanity or toxicity.

## Architecture

- **Base model**: BART-base (139M params) -- small enough for consumer GPUs
- **Fine-tuning**: LoRA adapters (~1.5M trainable params, ~1.1% of total)
- **Data**: ParaDetox dataset + 3-pass child-friendly augmentation
- **Safety net**: Regex-based euphemism post-processor catches any model leakage
- **Hardware**: Trained on RTX 4060 (8GB VRAM) with FP16 + gradient checkpointing

## Evaluation

### English TextDetox benchmark

**275/391 rewrites (70.3%)** passed the toxicity classifier after BART + LoRA and dictionary cleanup. The test covered every eligible example in the English TextDetox split after filtering for duplicates and overlap with ParaDetox.

| Variant | Classified neutral |
| --- | ---: |
| Original input | 9/391 (2.3%) |
| Dictionary only | 188/391 (48.1%) |
| Plain BART (no fine-tuning) | 9/391 (2.3%) |
| Plain BART + dictionary | 187/391 (47.8%) |
| BART + LoRA | 272/391 (69.6%) |
| **BART + LoRA + dictionary** | **275/391 (70.3%)** |
| Human reference | 372/391 (95.1%) |

Plain BART left **389/391** inputs unchanged after token normalization. Starting from the same BART checkpoint, the trained LoRA adapter raised the classifier pass rate by **67.3 percentage points** before dictionary cleanup.

Of the 382 inputs the classifier originally flagged, **266 (69.6%)** passed after the full pipeline. These figures measure classifier neutrality on this benchmark, not meaning preservation, fluency, or general safety. See the [full report](docs/beepbot-textdetox-en-2026-12-14.md) and the aggregate results for [fine-tuned BART](docs/evaluation/textdetox-en-2026-12-14.json) and [plain BART](docs/evaluation/textdetox-en-base-2026-12-14.json).

### Targeted exclamation benchmark

BeepBot was strongest on **standalone profanity exclamations** in a four-category pilot. On 40 fresh examples from that category, **39/40 (97.5%)** of the full pipeline's rewrites passed the toxicity classifier, and **40/40** removed the dictionary-matched profanity while retaining the words of the original statement.

![Four-category pilot, eight examples per category. Classifier-neutral counts before and after BeepBot: standalone exclamations 1 to 8, profane intensifiers 2 to 8, direct insults 0 to 3, implicit hostility 6 to 7.](docs/assets/beepbot-evaluation-pilot.svg)

![Fresh 40-example test. Neutral and lexical cleanup rates: original source 20% and 0%, dictionary only 97.5% and 100%, BART-LoRA alone 97.5% and 85%, full pipeline 97.5% and 100%.](docs/assets/beepbot-evaluation-holdout.svg)

Dictionary-only matched the full pipeline on this slice, so the result does not establish a model advantage or replace the broader TextDetox benchmark. See the [method, inputs, and per-example results](apps/compiler/benchmarks/targeted/README.md).

### Earlier ParaDetox benchmark

On a separate set of 75 distinct ParaDetox inputs, the fine-tuned model passed **21/75 (28.0%)**, with or without dictionary cleanup. Dictionary-only passed **2/75 (2.7%)**; the original inputs passed **0/75**. This is a different dataset and should not be pooled with the TextDetox or targeted results. See the [earlier run report](docs/beepbot-sta-2026-12-14.md).

### Single-core WASM throughput

BeepBot generated **19.92 output tokens per second** on **one logical CPU** of an Intel Xeon Platinum 8573C. This was a warmed-up, batch-size-one run using the FP32 ONNX model and ONNX Runtime Web's WASM backend in Node.js. Across 15 timed requests, it generated 156 tokens in 7.832 seconds. Median generation time was 511 ms; the 95th percentile was 764 ms. This measures CPU inference, not browser-tab performance or first-load time.

[Benchmark setup and reproduction steps](docs/beepbot-wasm-benchmark.md) · [Raw timings](docs/evaluation/wasm-single-core-2026-12-14.json)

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

# Start the web app
bun run dev

# Build, lint, or test individual projects
bun run build
bun run lint
bun run format
bun run test

# Inspect the Nx project graph
bun run graph
```

For local WebGPU inference, download the browser model bundles from
[RajveeerSingh/beepbot](https://huggingface.co/RajveeerSingh/beepbot), or export
them with `bun run export:onnx`, then run `just dev`.

## Project Structure

```
beepbot/
  apps/
    web/                    # Browser application and local ONNX inference
    compiler/               # Python training, evaluation, and inference tools
      src/slm/              # Installable Python package
      scripts/              # Workflow entry points
      configs/              # Training configuration
      data/                 # Dataset and safety dictionary
      tests/                # Compiler tests
  output/                   # Local model artifacts (ignored; hosted on Hugging Face)
  docs/                     # Technical and project documentation
  nx.json                   # Nx task defaults
  package.json              # Workspace scripts and Nx dependency
  devenv.nix                # Full-stack development environment
```

The repository follows the conventional polyglot monorepo split: deployable
applications live under `apps/`, while the Python importable code uses the
PyPA-recommended `src/` layout. The browser and Python paths are intentionally
separate because browser inference does not depend on the API.
