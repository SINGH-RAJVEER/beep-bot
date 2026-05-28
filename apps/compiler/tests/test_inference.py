"""Tests for inference pipeline (unit tests that don't require a trained model)."""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from slm.postprocess import EuphemismPostProcessor

DICT_PATH = Path(__file__).parent.parent / "data" / "euphemism_dict.json"


class TestInferencePipeline:
    """Tests for the overall inference flow using mocked model."""

    def test_postprocessor_catches_model_leakage(self):
        """Even if the model outputs toxic words, post-processor catches them."""
        pp = EuphemismPostProcessor(DICT_PATH)

        # Simulate model outputting toxic words
        model_output = "this is really fucking stupid"
        result = pp.process(model_output)

        assert "fucking" not in result.lower()
        assert "stupid" not in result.lower()
        assert "freaking" in result.lower() or "flipping" in result.lower()
        assert "silly" in result.lower() or "goofy" in result.lower()

    def test_postprocessor_preserves_clean_output(self):
        """Clean model output should pass through unchanged."""
        pp = EuphemismPostProcessor(DICT_PATH)

        model_output = "this is really wonderful and great"
        result = pp.process(model_output)
        assert result == model_output

    def test_postprocessor_handles_edge_cases(self):
        """Test various edge cases."""
        pp = EuphemismPostProcessor(DICT_PATH)

        # Empty string
        assert pp.process("") == ""

        # Only punctuation
        assert pp.process("...") == "..."

        # Mixed case
        result = pp.process("DAMN it")
        assert "damn" not in result.lower()
