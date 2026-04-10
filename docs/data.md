# Data Pipeline

## Source Datasets

### ParaDetox (`s-nlp/paradetox`)
- ~20,000 toxic/neutral sentence pairs
- Crowdsourced detoxification: workers rewrote toxic sentences into neutral ones
- Multiple neutral references per toxic input
- **Problem**: Workers often just deleted profanity instead of replacing it

### TextDetox EN (`textdetox/multilingual_paradetox`)
- ~400 additional English pairs
- Optional supplement (script continues without it if download fails)

## Augmentation Pipeline

Run with:
```bash
uv run python data/prepare_dataset.py
```

### Pass A: Deletion Fixing

ParaDetox workers frequently removed profanity entirely:
- "this is fucking great" -> "this is great" (word deleted)

Pass A detects these deletions and creates new pairs with euphemism insertions:
- "this is fucking great" -> "this is freaking great" (euphemism inserted)

**How it works:**
1. Tokenize both toxic and neutral sentences
2. Find toxic words present in source but absent from target
3. Check sentences are >50% similar (SequenceMatcher) -- confirms deletion was the main edit
4. Replace toxic words with random euphemisms from the dictionary

### Pass B: Substitution Enhancement

Some ParaDetox neutral targets still contain mildly profane words. Pass B replaces them:
- "that's so stupid of him" -> "that's so silly of him"

### Pass C: Synthetic Pairs

Generates additional training data by directly applying euphemism substitutions to toxic sentences:
- Input: "what the fuck is this shit"
- Output: "what the fudge is this shoot"

Uses longest-first regex matching to handle multi-word phrases correctly.

### Deduplication

After all passes, removes exact duplicate (input, target) pairs (case-insensitive).

### Final Split

- **Train**: 90%
- **Validation**: 5%
- **Test**: 5%

Saved as HuggingFace `DatasetDict` to `data/processed/`.

## Euphemism Dictionary

Located at `data/euphemism_dict.json`. Contains 66 entries mapping profane words/phrases to child-friendly alternatives:

```json
{
  "fuck": ["fudge", "frick"],
  "fucking": ["freaking", "flipping", "ducking"],
  "shit": ["shoot", "sugar", "shucks"],
  "asshole": ["meanie", "jerk", "bully"],
  "shut up": ["hush", "shh", "zip it"],
  ...
}
```

Each entry has multiple alternatives. During augmentation, alternatives are chosen randomly for variety. During post-processing, the first alternative is always used (deterministic).

### Coverage

The dictionary covers:
- Core profanity and their inflected forms (fuck, fucking, fucked, fucker, fucks)
- Insults (idiot, moron, stupid, dumb, retard)
- Slurs (slut, whore, cunt, twat)
- Abbreviations (wtf, stfu, lmao)
- British English variants (arse, bollocks, bugger, tosser, wanker)
- Multi-word phrases (shut up, screw you)

### Adding New Words

Edit `data/euphemism_dict.json` directly. The key is the profane word (lowercase), and the value is a list of child-friendly replacements:

```json
{
  "newword": ["replacement1", "replacement2"]
}
```

After editing, re-run data preparation (`uv run python data/prepare_dataset.py`) to regenerate augmented data, then retrain.

## Dataset Statistics

Expected after augmentation:
- **Raw pairs**: ~20,000-20,400
- **After augmentation**: ~25,000-30,000
- **Train split**: ~22,500-27,000
- **Validation split**: ~1,250-1,500
- **Test split**: ~1,250-1,500
