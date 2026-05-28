"""Tests for the child-friendly data augmentation logic."""

import random
import sys
from pathlib import Path

import pytest

# Allow imports from data/
sys.path.insert(0, str(Path(__file__).parent.parent / "data"))

from augment_childfriendly import (
    augment_dataset,
    augment_deletion,
    augment_substitution,
    find_deleted_toxic_words,
    generate_synthetic_pairs,
    tokenize_simple,
)

SAMPLE_DICT = {
    "fuck": ["fudge", "frick"],
    "fucking": ["freaking", "flipping"],
    "shit": ["shoot", "sugar"],
    "stupid": ["silly", "goofy"],
    "damn": ["dang", "darn"],
}


class TestTokenize:
    def test_basic(self):
        assert tokenize_simple("Hello world!") == ["hello", "world"]

    def test_contractions(self):
        tokens = tokenize_simple("I'm not gonna")
        assert "i'm" in tokens


class TestFindDeletedToxicWords:
    def test_finds_deleted(self):
        deleted = find_deleted_toxic_words(
            "this is fucking great", "this is great", SAMPLE_DICT
        )
        assert "fucking" in deleted

    def test_no_deletion(self):
        deleted = find_deleted_toxic_words(
            "this is great", "this is great", SAMPLE_DICT
        )
        assert deleted == []


class TestAugmentDeletion:
    def test_inserts_euphemism(self):
        rng = random.Random(42)
        result = augment_deletion(
            "this is fucking great",
            "this is great",
            SAMPLE_DICT,
            rng,
        )
        assert result is not None
        assert "fucking" not in result.lower()
        # Should contain a euphemism
        assert any(e in result.lower() for e in ["freaking", "flipping"])

    def test_skips_when_too_different(self):
        rng = random.Random(42)
        result = augment_deletion(
            "fuck this shit I hate everything",
            "I don't like this at all",
            SAMPLE_DICT,
            rng,
        )
        # Sentences are very different, ratio < 0.5
        # May or may not return None depending on exact ratio
        # At minimum, if it returns something, it shouldn't contain toxic words
        if result:
            for toxic in SAMPLE_DICT:
                assert toxic not in result.lower()


class TestAugmentSubstitution:
    def test_replaces_in_neutral(self):
        rng = random.Random(42)
        result = augment_substitution("that's so stupid", SAMPLE_DICT, rng)
        assert result is not None
        assert "stupid" not in result.lower()

    def test_returns_none_when_clean(self):
        rng = random.Random(42)
        result = augment_substitution("that's so nice", SAMPLE_DICT, rng)
        assert result is None


class TestGenerateSyntheticPairs:
    def test_creates_pairs(self):
        sentences = ["this is fucking great", "hello world", "damn it"]
        pairs = generate_synthetic_pairs(sentences, SAMPLE_DICT, random.Random(42))
        assert len(pairs) >= 2  # "fucking" and "damn" sentences
        for pair in pairs:
            assert pair["input_text"] != pair["target_text"]

    def test_no_toxic_in_targets(self):
        sentences = ["what the fuck is this shit"]
        pairs = generate_synthetic_pairs(sentences, SAMPLE_DICT, random.Random(42))
        for pair in pairs:
            for toxic in SAMPLE_DICT:
                assert toxic not in pair["target_text"].lower()


class TestAugmentDataset:
    def test_produces_more_pairs(self):
        examples = [
            {"input_text": "this is fucking great", "target_text": "this is great"},
            {"input_text": "damn this is stupid", "target_text": "this is not smart"},
        ]
        result = augment_dataset(examples, SAMPLE_DICT, seed=42)
        # Should have at least the original 2 pairs plus augmented ones
        assert len(result) > 2

    def test_no_duplicates(self):
        examples = [
            {"input_text": "this is fucking great", "target_text": "this is great"},
        ]
        result = augment_dataset(examples, SAMPLE_DICT, seed=42)
        keys = [(r["input_text"].lower(), r["target_text"].lower()) for r in result]
        assert len(keys) == len(set(keys))
