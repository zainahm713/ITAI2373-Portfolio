"""Manually repeat the three documented live translation probes (network required)."""

from src.data_processing.data_validator import load_archive
from src.multilingual.translator import Translator

if __name__ == "__main__":
    client = Translator(load_archive(), live=True)
    cases = [
        ("The council postponed the vote.", "en", "es"),
        ("The telescope observed the Moon.", "en", "es"),
        ("El banco mantuvo la tasa sin cambios.", "es", "en"),
    ]
    for text, source, target in cases:
        print(text, "→", client.translate(text, source, target)["text"])
