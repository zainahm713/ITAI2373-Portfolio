import unittest

from src.analysis.classifier import classify, load_classifier
from src.analysis.sentiment_analyzer import score


class ClassificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_classifier()

    def test_hierarchy(self):
        ans = classify(
            self.model,
            "The football team won the league championship with a winning goal.",
        )
        self.assertEqual(
            (ans["desk"], ans["section"]), ("sport", "culture and leisure")
        )
        self.assertTrue(0 < ans["confidence"] <= 1)

    def test_invalid_text(self):
        with self.assertRaises(ValueError):
            classify(self.model, " ")

    def test_sentiment(self):
        self.assertEqual(score("The terrible flood damaged homes.")["tone"], "negative")
