# SLM-Detox: Child-Friendly Text Detoxification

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

## Quick Start

```bash
# Install dependencies
uv sync

# Full pipeline: data prep + training + evaluation
bash scripts/run_train.sh
bash scripts/run_eval.sh

# Interactive inference
uv run python -m slm.inference --adapter output/bart-detox-childfriendly/final_adapter
```

## Documentation

| Document | Description |
|----------|-------------|
| [Architecture](architecture.md) | System design, model choice, augmentation strategy |
| [Setup](setup.md) | Environment setup and dependency installation |
| [Training](training.md) | Training pipeline, config options, GPU optimization |
| [Evaluation](evaluation.md) | Metrics definitions, targets, and how to interpret results |
| [Usage](usage.md) | Inference API, interactive mode, batch processing |
| [Data](data.md) | Dataset preparation, augmentation passes, euphemism dictionary |

## Project Structure

```
beepbot/
  configs/
    train_config.yaml       # All hyperparameters
  data/
    euphemism_dict.json     # 66 profanity -> child-friendly mappings
    prepare_dataset.py      # Downloads ParaDetox + runs augmentation
    augment_childfriendly.py # 3-pass augmentation logic
  src/slm/
    model.py                # BART + LoRA loading
    train.py                # Training entry point
    inference.py            # Detoxifier class
    postprocess.py          # Deterministic safety net
    evaluate.py             # STA/SIM/FL/CF/J metrics
  scripts/
    run_train.sh            # Full training pipeline
    run_eval.sh             # Evaluation script
  tests/
    test_augmentation.py    # Augmentation unit tests
    test_postprocess.py     # Post-processor tests
    test_inference.py       # Inference pipeline tests
  docs/                     # This documentation
```

## Key Design Decisions

1. **BART-base over larger models**: Fits in 8GB VRAM without quantization
2. **LoRA over full fine-tuning**: 70x fewer trainable parameters, same quality for this task
3. **Post-processor safety net**: Deterministic guarantee -- zero profanity in output regardless of model quality
4. **3-pass augmentation**: Fixes ParaDetox's deletion-heavy style, adds child-friendly vocabulary
5. **Longest-first regex matching**: Handles multi-word phrases ("shut up") before individual words
