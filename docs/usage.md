# Usage Guide

## Interactive Mode

```bash
uv run python -m slm.inference \
    --adapter output/bart-detox-childfriendly/final_adapter \
    --dict data/euphemism_dict.json
```

Then type sentences:

```
> this is fucking bullshit
  -> this is freaking baloney

> shut up you stupid idiot
  -> hush you silly goose

> what an asshole, he ruined everything
  -> what a jerk, he ruined everything

> Ctrl+C
Bye!
```

## Python API

### Basic Usage

```python
from slm.inference import Detoxifier

detoxifier = Detoxifier(
    adapter_path="output/bart-detox-childfriendly/final_adapter",
    euphemism_dict_path="data/euphemism_dict.json",
)

# Single text
result = detoxifier.detoxify("this is fucking great")
print(result)  # "this is freaking great"
```

### Batch Processing

```python
texts = [
    "what the hell is going on",
    "you're such an idiot",
    "that's complete bullshit",
]

results = detoxifier.detoxify_batch(texts, batch_size=16)
for original, clean in zip(texts, results):
    print(f"{original} -> {clean}")
```

### Configuration Options

```python
detoxifier = Detoxifier(
    adapter_path="output/bart-detox-childfriendly/final_adapter",
    euphemism_dict_path="data/euphemism_dict.json",
    base_model="facebook/bart-base",  # default
    device="cuda",                     # auto-detected if None
)

result = detoxifier.detoxify(
    text="some input",
    num_beams=4,       # beam search width (default: 4)
    max_length=128,    # max output tokens (default: 128)
)
```

## Post-Processor Only

If you just need the deterministic regex-based replacement (no model):

```python
from slm.postprocess import EuphemismPostProcessor

pp = EuphemismPostProcessor("data/euphemism_dict.json")

# Replace toxic words
clean = pp.process("that's fucking stupid")
print(clean)  # "that's fudge silly"

# Check if text contains toxic words
has_toxic = pp.contains_toxic("what the hell")
print(has_toxic)  # True
```

The post-processor:
- Handles multi-word phrases ("shut up" -> "hush")
- Preserves capitalization (DAMN -> DANG, Damn -> Dang)
- Matches longest phrases first to avoid partial replacements

## Performance Notes

- **Single inference**: ~50ms on RTX 4060 (beam search with 4 beams)
- **Batch inference**: ~15ms/sample at batch_size=16
- **CPU inference**: ~200ms/sample (functional but slower)
- The model uses FP16 on GPU automatically

## Browser Inference

Export the merged adapter for the web application with `bun run export:onnx`. The generated ONNX encoder and decoder graphs, tokenizer, and safety dictionary are served from `apps/web/public/models/beepbot`.

The web client first loads the local FP16 bundle with Transformers.js and ONNX
Runtime Web's WebGPU execution provider. If WebGPU is unavailable, cannot
create a model session, or fails an inference call, it automatically retries
with the local FP32 bundle and the WASM execution provider. The client performs
inference entirely in the browser and does not send text to a backend.
