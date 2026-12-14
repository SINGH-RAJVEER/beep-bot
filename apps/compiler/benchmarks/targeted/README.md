# Targeted benchmark: standalone profanity exclamations

BeepBot's full pipeline preserved the rest of the sentence and removed the dictionary-matched exclamation in **40/40** new examples. The same RoBERTa classifier used in the earlier evaluation marked **39/40 (97.5%)** outputs neutral. Of the 32 inputs it originally flagged, **31/32 (96.9%)** switched to neutral. This is a narrow synthetic benchmark, not general detoxification accuracy.

## How the slice was chosen

A 32-example pilot tested four categories (eight each). The numbers below are classifier-neutral counts out of eight, including any already-neutral inputs.

| Pilot category | Original | Dictionary only | BART-LoRA alone | BART-LoRA + dictionary |
| --- | ---: | ---: | ---: | ---: |
| Standalone swear-word exclamations | 1 | 7 | 7 | 8 |
| Profanity used as an intensifier | 2 | 8 | 8 | 8 |
| Direct insults | 0 | 1 | 3 | 3 |
| Implicit hostility | 6 | 6 | 7 | 7 |

The first two slices tied for classifier neutrality after cleanup; exclamations had better lexical cleanup (8/8 vs. 6/8) under the benchmark's narrow requirement to preserve all non-dictionary words in order. That requirement also counts some valid rephrasings as misses, so these are not general rewrite-quality scores. The classifier already passed six of eight implicitly hostile originals, illustrating why a high neutral rate alone is not evidence of harm reduction.

## Fresh holdout results

After the pilot, we wrote 40 new short English sentences with a standalone, non-directed exclamation followed by an ordinary statement. The five lead words appear eight times each. The file was fixed and hashed before inference. No examples were removed, replaced, or drawn from the pilot. Exact token-normalized source matches against the cached ParaDetox and English TextDetox revisions used in PR #1: zero. This cannot rule out near duplicates or overlap with BART pretraining.

| Variant | Classifier neutral (of 40) | Flagged → neutral (of 32 initially flagged) | Lexical cleanup (of 40) |
| --- | ---: | ---: | ---: |
| Original | 8 | 0 | 0 |
| Dictionary only | 39 | 31 | 40 |
| BART-LoRA alone | 39 | 31 | 34 |
| BART-LoRA + dictionary | **39** | **31** | **40** |

Lexical cleanup requires a changed output, no remaining dictionary match, and retention of the input's non-dictionary words in order, ignoring case and punctuation. All 40 final outputs retained the original statement on inspection. The regex fixed six swear-word exclamations BART copied; the classifier was already marking those six as neutral. One final output with “shoot” still failed the classifier. Dictionary-only matched the full pipeline on both metrics, so this slice demonstrates a pipeline strength but does not show that the model improved results over the simpler baseline. The earlier [broader benchmark](https://github.com/SINGH-RAJVEER/beepbot/pull/1) is separate and remains unchanged.

## Reproduce

From `apps/compiler`, with the compiler's Python dependencies installed:

```sh
PYTHONPATH=src python benchmarks/targeted/evaluate_targeted.py --input benchmarks/targeted/pilot.tsv --out pilot-result.json
PYTHONPATH=src python benchmarks/targeted/evaluate_targeted.py --input benchmarks/targeted/holdout.tsv --out holdout-result.json
```

The checked-in result files include pinned model revisions, generation settings, and per-example decisions. This used CPU PyTorch and the published adapter merged into BART; it was not a browser runtime test.
