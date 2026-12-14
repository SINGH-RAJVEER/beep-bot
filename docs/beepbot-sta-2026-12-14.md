# BeepBot style transfer evaluation: 2026-12-14

For the broader English TextDetox result, see [the separate 391-example evaluation](beepbot-textdetox-en-2026-12-14.md).

This evaluates the published BART + LoRA adapter in PyTorch on CPU. Style transfer accuracy (STA) here is the fraction of outputs that the repository's [RoBERTa toxicity classifier](https://huggingface.co/s-nlp/roberta_toxicity_classifier) labeled **neutral**, not exact-match accuracy or a human safety rating.

| Variant | Classified neutral | STA |
| --- | ---: | ---: |
| Original input | 0 / 75 | 0.0% |
| Dictionary only | 2 / 75 | 2.7% |
| BART + LoRA, before dictionary cleanup | 21 / 75 | 28.0% |
| BART + LoRA, after dictionary cleanup | 21 / 75 | 28.0% |

On this subset, the model produced more classifier-neutral outputs than the dictionary alone. The dictionary cleanup did not change the **aggregate** model pass rate. These results don't measure semantic preservation or fluency, and they don't establish that any output is safe for children. The thresholds and examples in [the evaluation reference](evaluation.md) are not achieved scores.

## Sample

The evaluation used 75 distinct ParaDetox inputs with no exact normalized match in the reconstructed training or validation splits. The optional TextDetox loader contributed no rows because the pinned snapshot exposes language-specific splits rather than the `train` split requested by the loader. The aggregate record includes the sample counts and dataset revisions.

## Reproduce

From `apps/compiler`, install the project's dependencies. Use [the aggregate run record](evaluation/sta-2026-12-14.json) for exact model, dataset and package versions. Then run:

```sh
PYTHONPATH=src uv run python scripts/evaluate_sta.py \
  --revision-file ../../docs/evaluation/sta-2026-12-14.json \
  --out eval_sta.json
```

The script compares all four variants on the same inputs, using beam width 4, maximum generation length 128, and no repeated three-grams. It writes aggregate counts only. It does not change training data preparation or the browser model.
