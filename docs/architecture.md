# Architecture

## System Overview

```
Input Text ──> BART-base + LoRA ──> Raw Output ──> Euphemism Post-Processor ──> Clean Output
                    |                                        |
              (learned rewrites)                   (deterministic safety net)
```

The system has two stages:
1. **Neural rewriting**: BART-base with LoRA adapters generates a natural-sounding child-friendly version
2. **Deterministic cleanup**: Regex-based post-processor catches any remaining toxic words using the euphemism dictionary

This two-stage design means the model can learn natural rephrasing (which a regex can't do), while the post-processor guarantees safety (which a model can't guarantee).

## Why BART-base

| Model | Params | VRAM (FP16) | Quality | Training Time (RTX 4060) |
|-------|--------|-------------|---------|--------------------------|
| BART-base | 139M | ~1.5GB | Good for seq2seq | ~1-2 hours |
| T5-small | 60M | ~0.8GB | Slightly worse | ~45 min |
| BART-large | 406M | ~4GB | Better | ~4-6 hours |
| T5-base | 220M | ~2.5GB | Similar | ~2-3 hours |

BART-base was chosen because:
- **Seq2seq native**: Pre-trained with text infilling, ideal for rewriting tasks
- **Size sweet spot**: Large enough for quality, small enough for RTX 4060
- **Well-supported**: Excellent HuggingFace/PEFT integration
- **Proven**: Used successfully in ParaDetox and similar detoxification papers

## LoRA Configuration

```yaml
lora_r: 16          # Rank of low-rank matrices
lora_alpha: 32      # Scaling factor (alpha/r = 2)
lora_dropout: 0.05  # Regularization
target_modules:      # Which attention/FFN layers to adapt
  - q_proj
  - v_proj
  - k_proj
  - out_proj
  - fc1
  - fc2
```

This targets all attention projections plus both feed-forward layers in every transformer block. With r=16, this adds ~1.5M trainable parameters (1.1% of total), keeping memory usage minimal while giving the model enough capacity to learn detoxification patterns.

## Data Pipeline

```
ParaDetox (~20k pairs)     TextDetox EN (~400 pairs)
         |                          |
         └──────────┬───────────────┘
                    |
            Raw (toxic, neutral) pairs
                    |
         ┌──────────┼──────────┐
         |          |          |
     Pass A      Pass B     Pass C
    (fix dels)  (enhance)  (synthetic)
         |          |          |
         └──────────┼──────────┘
                    |
              Deduplication
                    |
           ~25-30k augmented pairs
                    |
            90/5/5 train/val/test
```

### Pass A: Deletion Fixing
ParaDetox often removes profanity entirely ("this is fucking great" -> "this is great"). Pass A detects these deletions and inserts euphemisms instead ("this is freaking great"), teaching the model to substitute rather than delete.

### Pass B: Substitution Enhancement
Replaces any toxic words that survived in ParaDetox's neutral targets with child-friendly alternatives from the euphemism dictionary.

### Pass C: Synthetic Pairs
Generates additional training pairs by directly applying euphemism substitutions to toxic sentences. This increases coverage for profanity patterns not well-represented in ParaDetox.

## Post-Processor

The `EuphemismPostProcessor` is a deterministic safety net:

1. Loads the euphemism dictionary (66 entries)
2. Builds a single regex pattern, sorted longest-first (handles "shut up" before "shut")
3. Replaces any match with the default (first) euphemism
4. Preserves capitalization (DAMN -> DANG, Damn -> Dang)

This runs on every model output. Even if the model generates toxic words (which can happen with any neural model), the post-processor catches them. The result is a hard guarantee: **zero profanity in final output**.

## Evaluation Metrics

| Metric | What It Measures | Target | How |
|--------|-----------------|--------|-----|
| STA | Style Transfer Accuracy | >0.90 | RoBERTa toxicity classifier |
| SIM | Semantic Similarity | >0.70 | Sentence-BERT cosine similarity |
| FL | Fluency | >0.85 | CoLA acceptability classifier |
| CF | Child-Friendliness | >0.80 | Zero toxic dict hits on raw output |
| J | Joint (STA x SIM x FL) | >0.55 | Headline metric from ParaDetox |

CF is measured on raw model output (before post-processing) to assess the model's own ability to avoid profanity. The other metrics use final output (after post-processing).
