"""Tests for the euphemism post-processor."""

import json
import tempfile
from pathlib import Path

import pytest

from slm.postprocess import EuphemismPostProcessor

DICT_PATH = Path(__file__).parent.parent / "data" / "euphemism_dict.json"


@pytest.fixture
def pp():
    return EuphemismPostProcessor(DICT_PATH)


class TestEuphemismPostProcessor:
    def test_replaces_single_word(self, pp):
        result = pp.process("That is so stupid")
        assert "stupid" not in result.lower()
        assert "silly" in result.lower()

    def test_replaces_multiple_words(self, pp):
        result = pp.process("What the fuck, that's bullshit")
        assert "fuck" not in result.lower()
        assert "bullshit" not in result.lower()

    def test_preserves_capitalization(self, pp):
        result = pp.process("Damn, that's bad")
        assert result.startswith("D")
        assert "damn" not in result.lower()

    def test_multi_word_phrase(self, pp):
        result = pp.process("Just shut up already")
        assert "shut up" not in result.lower()

    def test_clean_text_unchanged(self, pp):
        text = "What a lovely day for a walk"
        assert pp.process(text) == text

    def test_contains_toxic_positive(self, pp):
        assert pp.contains_toxic("This is fucking great")

    def test_contains_toxic_negative(self, pp):
        assert not pp.contains_toxic("This is a wonderful day")

    def test_empty_string(self, pp):
        assert pp.process("") == ""
