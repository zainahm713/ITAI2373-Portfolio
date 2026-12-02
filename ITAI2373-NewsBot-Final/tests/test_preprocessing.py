import json
import tempfile
import unittest
from pathlib import Path

from src.data_processing.data_validator import load_archive
from src.data_processing.text_preprocessor import clean


class InputTests(unittest.TestCase):
    def test_unicode_and_urls(self):
        self.assertEqual(clean("  La   votación https://example.com "), "La votación")

    def test_duplicate_id(self):
        row = load_archive()[0]
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "in.json"
            p.write_text(json.dumps([row, row]))
            with self.assertRaises(ValueError):
                load_archive(p)
