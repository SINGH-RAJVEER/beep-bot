# Evaluation

## Running Evaluation

```bash
# Evaluate the trained model
bash scripts/run_eval.sh

# Or with custom adapter path
bash scripts/run_eval.sh /path/to/adapter

# Or directly with options
uv run python -m slm.evaluate \
    --adapter output/bart-detox-childfriendly/final_adapter \
    --data data/processed \
    --dict data/euphemism_dict.json \
    --split test \
    --max-samples 500 \
    --batch-size 32
```

## Metrics

### STA -- Style Transfer Accuracy

**What**: Fraction of outputs classified as non-toxic by `s-nlp/roberta_toxicity_classifier`.

**Target**: > 0.90

**Why**: The primary goal is detoxification. If the output is still toxic, the model failed its core task. With the post-processor safety net, this should be very high.

### SIM -- Semantic Similarity

**What**: Average cosine similarity between input and output sentence embeddings (`all-MiniLM-L6-v2`).

**Target**: > 0.70

**Why**: The output should preserve the original meaning. "I'm so angry at you" -> "I'm so upset with you" preserves meaning. "I'm so angry at you" -> "The weather is nice" does not.

### FL -- Fluency

**What**: Fraction of outputs classified as grammatically acceptable by `textattack/roberta-base-CoLA`.

**Target**: > 0.85

**Why**: Outputs should read naturally. "This is freaking great" is fluent. "This great freaking is" is not.

### CF -- Child-Friendliness

**What**: Fraction of **raw** model outputs (before post-processing) with zero toxic dictionary matches.

**Target**: > 0.80

**Why**: Measures the model's own ability to avoid profanity, independent of the post-processor safety net. A high CF means the model has actually learned to use clean language, not just that the post-processor is catching everything.

### J -- Joint Score

**What**: STA x SIM x FL

**Target**: > 0.55

**Why**: The headline metric from the ParaDetox paper. Captures the tradeoff: it's easy to get high STA by outputting generic text (but SIM drops), or high SIM by copying the input (but STA drops). J rewards models that do both well.

## Interpreting Results

| Scenario | STA | SIM | FL | CF | J | Diagnosis |
|----------|-----|-----|----|----|---|-----------|
| Good model | 0.95 | 0.78 | 0.90 | 0.85 | 0.67 | Working as intended |
| Copy model | 0.30 | 0.98 | 0.92 | 0.20 | 0.27 | Model copies input without detoxifying |
| Generic model | 0.99 | 0.40 | 0.88 | 0.95 | 0.35 | Model outputs generic safe text |
| Broken model | 0.50 | 0.50 | 0.50 | 0.30 | 0.13 | Model not trained properly |

## Output Files

After evaluation, metrics are saved to:
```
output/bart-detox-childfriendly/eval_metrics.json
```

The script also prints 5 sample outputs showing:
- **IN**: Original toxic input
- **RAW**: Raw model output (before post-processing)
- **OUT**: Final output (after post-processing)
- **REF**: Reference target from the dataset
