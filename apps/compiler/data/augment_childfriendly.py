"""Core augmentation logic to transform ParaDetox neutral targets into child-friendly ones."""

import json
import random
import re
from difflib import SequenceMatcher
from pathlib import Path


def load_euphemism_dict(path: str | Path) -> dict[str, list[str]]:
    with open(path) as f:
        return json.load(f)


def replace_term(text: str, term: str, replacement: str, count: int = 0) -> str:
    """Replace a whole-word term while preserving simple capitalization."""
    pattern = re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE)

    def _replace(match: re.Match[str]) -> str:
        original = match.group(0)
        if original.isupper():
            return replacement.upper()
        if original[0].isupper():
            return replacement.capitalize()
        return replacement

    return pattern.sub(_replace, text, count=count)


def tokenize_simple(text: str) -> list[str]:
    """Split text into lowercase words."""
    return re.findall(r"\b\w+(?:'\w+)?\b", text.lower())


def find_deleted_toxic_words(
    toxic: str, neutral: str, euphemism_dict: dict[str, list[str]]
) -> list[str]:
    """Find toxic words present in source but absent from target."""
    toxic_tokens = tokenize_simple(toxic)
    neutral_tokens = set(tokenize_simple(neutral))
    deleted = []
    seen = set()
    for word in toxic_tokens:
        if word in euphemism_dict and word not in neutral_tokens and word not in seen:
            deleted.append(word)
            seen.add(word)
    return deleted


def augment_deletion(
    toxic: str,
    neutral: str,
    euphemism_dict: dict[str, list[str]],
    rng: random.Random,
) -> str | None:
    """Pass A: Where ParaDetox deleted a profane word, insert a euphemism instead.

    Uses the toxic source as a template — replaces the profane word with a euphemism
    and keeps the rest of the toxic sentence structure, but only if the neutral target
    is sufficiently similar to the toxic source (meaning deletion was the main edit).
    """
    deleted_words = find_deleted_toxic_words(toxic, neutral, euphemism_dict)
    if not deleted_words:
        return None

    # Check that toxic and neutral are similar enough (deletion was the main change)
    ratio = SequenceMatcher(None, toxic.lower(), neutral.lower()).ratio()
    if ratio < 0.5:
        return None

    # Build the augmented target by replacing toxic words in the neutral sentence's
    # context. We use the neutral target as the base and try to insert euphemisms
    # at positions where words were removed.
    # Simpler approach: use the toxic source, replace profane words with euphemisms.
    result = toxic
    for word in deleted_words:
        euphemism = rng.choice(euphemism_dict[word])
        result = replace_term(result, word, euphemism, count=1)

    # If the result still looks too similar to the toxic input (other toxic words remain),
    # apply any remaining euphemism substitutions
    for word in tokenize_simple(result):
        if word in euphemism_dict and word in deleted_words:
            continue  # Already handled
        if word in euphemism_dict:
            euphemism = euphemism_dict[word][0]
            result = replace_term(result, word, euphemism, count=1)

    return result


def augment_substitution(
    neutral: str,
    euphemism_dict: dict[str, list[str]],
    rng: random.Random,
) -> str | None:
    """Pass B: Replace bland neutral substitutions with more playful euphemisms.

    Checks if the neutral target contains any words that could be swapped for
    more child-friendly alternatives (e.g., 'angry' -> kept, but if a profane word
    somehow survived, replace it).
    """
    tokens = tokenize_simple(neutral)
    has_match = any(t in euphemism_dict for t in tokens)
    if not has_match:
        return None

    result = neutral
    for token in tokens:
        if token in euphemism_dict:
            euphemism = rng.choice(euphemism_dict[token])
            result = replace_term(result, token, euphemism, count=1)

    if result.lower() == neutral.lower():
        return None
    return result


def generate_synthetic_pairs(
    toxic_sentences: list[str],
    euphemism_dict: dict[str, list[str]],
    rng: random.Random,
) -> list[dict[str, str]]:
    """Pass C: Create synthetic pairs by replacing profane words with euphemisms."""
    pairs = []
    # Sort keys longest-first for proper multi-word matching
    sorted_keys = sorted(euphemism_dict.keys(), key=len, reverse=True)
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in sorted_keys) + r")\b",
        re.IGNORECASE,
    )

    for sentence in toxic_sentences:
        if not pattern.search(sentence):
            continue

        def _replace(m):
            word = m.group(0).lower()
            if word not in euphemism_dict:
                return m.group(0)
            euphemism = rng.choice(euphemism_dict[word])
            if m.group(0)[0].isupper():
                return euphemism.capitalize()
            return euphemism

        new_sentence = pattern.sub(_replace, sentence)
        if new_sentence.lower() != sentence.lower():
            pairs.append({"input_text": sentence, "target_text": new_sentence})

    return pairs


def augment_dataset(
    examples: list[dict[str, str]],
    euphemism_dict: dict[str, list[str]],
    seed: int = 42,
) -> list[dict[str, str]]:
    """Run all augmentation passes on a list of (toxic, neutral) pairs.

    Returns the augmented dataset with original pairs preserved.
    """
    rng = random.Random(seed)
    augmented = []

    toxic_sentences = []
    for ex in examples:
        toxic = ex["input_text"]
        neutral = ex["target_text"]
        toxic_sentences.append(toxic)

        # Always keep the original neutral pair
        augmented.append({"input_text": toxic, "target_text": neutral})

        # Pass A: fix deletions
        aug_a = augment_deletion(toxic, neutral, euphemism_dict, rng)
        if aug_a and aug_a.lower() != neutral.lower():
            augmented.append({"input_text": toxic, "target_text": aug_a})

        # Pass B: enhance substitutions in neutral target
        aug_b = augment_substitution(neutral, euphemism_dict, rng)
        if aug_b:
            augmented.append({"input_text": toxic, "target_text": aug_b})

    # Pass C: synthetic pairs from toxic sentences
    synthetic = generate_synthetic_pairs(toxic_sentences, euphemism_dict, rng)
    augmented.extend(synthetic)

    # Deduplicate by (input, target) pair
    seen = set()
    deduped = []
    for pair in augmented:
        key = (pair["input_text"].strip().lower(), pair["target_text"].strip().lower())
        if key not in seen:
            seen.add(key)
            deduped.append(pair)

    return deduped
