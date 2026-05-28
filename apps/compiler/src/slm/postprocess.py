"""Deterministic euphemism post-processing safety net."""

import json
import re
from pathlib import Path


class EuphemismPostProcessor:
    """Regex-based safety net that replaces any remaining toxic words in model output.

    Uses the euphemism dictionary to guarantee no profane words appear in the final
    output, regardless of what the model generates. Matches longest entries first
    to handle multi-word phrases like "shut up" before individual words.
    """

    def __init__(self, dict_path: str | Path):
        with open(dict_path) as f:
            self.euphemisms: dict[str, list[str]] = json.load(f)

        # Build regex: sort longest-first for greedy multi-word matching
        sorted_keys = sorted(self.euphemisms.keys(), key=len, reverse=True)
        self.pattern = re.compile(
            r"\b(" + "|".join(re.escape(k) for k in sorted_keys) + r")\b",
            re.IGNORECASE,
        )

    def process(self, text: str) -> str:
        """Replace any toxic words with their default (first) euphemism."""

        def _replace(match: re.Match) -> str:
            word = match.group(0).lower()
            if word not in self.euphemisms:
                return match.group(0)
            replacement = self.euphemisms[word][0]
            # Preserve capitalization
            original = match.group(0)
            if original.isupper():
                return replacement.upper()
            if original[0].isupper():
                return replacement[0].upper() + replacement[1:]
            return replacement

        return self.pattern.sub(_replace, text)

    def contains_toxic(self, text: str) -> bool:
        """Check if text contains any words from the toxic dictionary."""
        return bool(self.pattern.search(text))
