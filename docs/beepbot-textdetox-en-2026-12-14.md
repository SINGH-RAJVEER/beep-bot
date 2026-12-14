# BeepBot evaluation on English TextDetox

The published BART + LoRA pipeline scored **275/391 (70.3%)** on English TextDetox (95% Wilson interval: 65.6% to 74.6%). Here style-transfer accuracy means the share of outputs the [RoBERTa toxicity classifier](https://huggingface.co/s-nlp/roberta_toxicity_classifier) marked neutral. This is a broader benchmark than the synthetic exclamation test, not a measure of production-wide accuracy or safety.

| Variant | Classifier-neutral | Initially flagged → neutral | Outputs matching the profanity dictionary |
| --- | ---: | ---: | ---: |
| Original input | 9/391 (2.3%) | 0/382 (0.0%) | 307/391 |
| Dictionary only | 188/391 (48.1%) | 179/382 (46.9%) | 0/391 |
| Plain BART (no fine-tuning) | 9/391 (2.3%) | 0/382 (0.0%) | 307/391 |
| Plain BART + dictionary | 187/391 (47.8%) | 178/382 (46.6%) | 0/391 |
| BART + LoRA, before dictionary cleanup | 272/391 (69.6%) | 263/382 (68.8%) | 5/391 |
| BART + LoRA, after dictionary cleanup | 275/391 (70.3%) | 266/382 (69.6%) | 0/391 |
| Human reference | 372/391 (95.1%) | 363/382 (95.0%) | 1/391 |

Plain BART used the same tokenizer, inputs, decoding configuration and classifier, with no LoRA weights loaded. Its raw output was unchanged for 389/391 inputs after token normalization. The 187/391 (47.8%) result for plain BART with cleanup was close to dictionary-only (188/391 (48.1%)).

For the fine-tuned model, dictionary cleanup changed 5 raw outputs, increasing the pass count by three. It removed all dictionary matches, but the classifier still flagged 116 final outputs. Those measures capture different things. This run does not independently measure fluency or semantic preservation.

## Score by whether the input matched the dictionary

| Source slice | Dictionary only | BART + LoRA | Full pipeline | Human reference |
| --- | ---: | ---: | ---: | ---: |
| At least one match | 183/307 (59.6%) | 232/307 (75.6%) | 235/307 (76.5%) | 294/307 (95.8%) |
| No match | 5/84 (6.0%) | 40/84 (47.6%) | 40/84 (47.6%) | 78/84 (92.9%) |

## Selection and reproducibility

This run evaluated every eligible distinct source in the pinned [English TextDetox split](https://huggingface.co/datasets/textdetox/multilingual_paradetox/tree/53eb3f15382ac581087e9468c0929f9cac8ad3e4). From 400 rows, it removed one duplicate and excluded two exact matches and six near matches against pinned ParaDetox source sentences. Exact matching normalizes Unicode and tokenizes case-insensitively; near matching checks overlap of distinct contiguous token five-grams (at least 80% of the smaller set). The original project loader requested a `train` split and did not load rows from this pinned TextDetox snapshot. These checks reduce known overlap, but cannot rule out all training-data or pretraining overlap. No row was kept or removed based on model or classifier outputs.

From `apps/compiler`:

```sh
PYTHONPATH=src uv run python scripts/evaluate_textdetox_en.py --out eval_textdetox_en.json
PYTHONPATH=src uv run python scripts/evaluate_textdetox_en.py --base-only --out eval_textdetox_en_base.json
```

The [aggregate result](evaluation/textdetox-en-2026-12-14.json) and [plain-BART run record](evaluation/textdetox-en-base-2026-12-14.json) contain dataset and dictionary hashes, model revisions, environment versions, and generation settings. The [original 75-example ParaDetox evaluation](beepbot-sta-2026-12-14.md) remains separate.
