# Training Guide

## Quick Start

```bash
# Full pipeline (data prep + training)
bash scripts/run_train.sh
```

Or step by step:

```bash
# Step 1: Prepare dataset
uv run python data/prepare_dataset.py

# Step 2: Train
CUDA_VISIBLE_DEVICES=0 uv run python -m slm.train --config configs/train_config.yaml
```

## What Happens During Training

1. **Data preparation** (first run only):
   - Downloads ParaDetox (~20k toxic/neutral pairs) from HuggingFace
   - Optionally downloads TextDetox EN (~400 additional pairs)
   - Runs 3-pass child-friendly augmentation (see [Data](data.md))
   - Saves processed dataset to `data/processed/`

2. **Model loading**:
   - Downloads `facebook/bart-base` from HuggingFace (~560MB)
   - Wraps with LoRA adapters (~1.5M trainable params)
   - Enables gradient checkpointing for VRAM efficiency

3. **Training loop** (5 epochs):
   - Effective batch size: 16 x 2 (gradient accumulation) = 32
   - Cosine learning rate schedule with warmup
   - FP16 mixed precision for speed + memory savings
   - Evaluation every 250 steps, saves best checkpoint by eval_loss

4. **Output**:
   - Checkpoints saved to `output/bart-detox-childfriendly/`
   - Final adapter saved to `output/bart-detox-childfriendly/final_adapter/`

## Configuration

All hyperparameters are in `configs/train_config.yaml`:

```yaml
# Model
base_model: "facebook/bart-base"
max_source_length: 128
max_target_length: 128

# LoRA
lora_r: 16                # Low-rank dimension
lora_alpha: 32             # Scaling factor
lora_dropout: 0.05         # Dropout on LoRA layers
lora_target_modules:       # Layers to adapt
  - "q_proj"
  - "v_proj"
  - "k_proj"
  - "out_proj"
  - "fc1"
  - "fc2"

# Training (optimized for RTX 4060 8GB VRAM)
num_epochs: 5
per_device_train_batch_size: 16
per_device_eval_batch_size: 32
gradient_accumulation_steps: 2
learning_rate: 3.0e-4
lr_scheduler_type: "cosine"
warmup_ratio: 0.06
weight_decay: 0.01
fp16: true
gradient_checkpointing: true
dataloader_num_workers: 4
dataloader_pin_memory: true

# Logging / Saving
output_dir: "output/bart-detox-childfriendly"
eval_strategy: "steps"
eval_steps: 250
save_strategy: "steps"
save_steps: 250
save_total_limit: 3
logging_steps: 50
load_best_model_at_end: true
metric_for_best_model: "eval_loss"
```

## RTX 4060 VRAM Budget

| Component | VRAM |
|-----------|------|
| BART-base weights (FP16) | ~280 MB |
| LoRA adapter params | ~3 MB |
| Optimizer states (AdamW, LoRA only) | ~12 MB |
| Activations (batch=16, seq=128) | ~1-2 GB |
| Gradient checkpointing overhead | ~200 MB |
| **Total estimated** | **~2-3 GB** |
| **Available (RTX 4060)** | **8 GB** |

There's plenty of headroom. If you want faster training, you can increase `per_device_train_batch_size` to 32 or disable `gradient_checkpointing`.

## Tuning Tips

**If training loss doesn't decrease:**
- Increase `learning_rate` to `5e-4`
- Increase `lora_r` to 32 (more capacity, ~3M params)
- Check dataset quality with sample inspection

**If overfitting (val loss increases while train loss drops):**
- Increase `lora_dropout` to 0.1
- Reduce `num_epochs` to 3
- Reduce `lora_r` to 8

**If VRAM runs out:**
- Reduce `per_device_train_batch_size` to 8 (increase `gradient_accumulation_steps` to 4)
- Ensure `gradient_checkpointing: true`
- Reduce `max_source_length` / `max_target_length` to 96

## Expected Training Time

On RTX 4060 with default config:
- ~25k training examples
- ~780 steps/epoch (25k / 32 effective batch)
- ~3900 total steps
- Estimated: **1-2 hours total**
