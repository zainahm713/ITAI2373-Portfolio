import json
import tempfile
import unittest
from pathlib import Path

from src.analysis.ner_extractor import entities
from src.conversation.query_processor import NewsBot, Session
from src.multilingual.language_detector import detect


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bot = NewsBot()

    def setUp(self):
        self.s = Session(self.bot)

    def test_translation_state_and_source(self):
        ids = [r["id"] for r in self.s.ask("find asteroid impact")["results"]]
        answer = self.s.ask("summarize the second one")
        other = self.s.ask("now in Spanish")
        self.assertEqual(other["id"], ids[1])
        self.assertEqual(other["sentence"], answer["sentence"])
        self.assertEqual(
            other["text"], self.bot.by_id[ids[1]]["es"][other["sentence"] - 1]
        )

    def test_compound(self):
        a = self.s.ask("find asteroid impact and summarize the second one in Spanish")
        self.assertEqual(a["summary"]["id"], a["results"][1]["id"])
        self.assertEqual(a["summary"]["language"], "es")

    def test_missing_and_reset(self):
        with self.assertRaises(ValueError):
            self.s.ask("now in Spanish")
        self.s.ask("find movies")
        self.s.ask("summarize the first")
        self.assertEqual(self.s.ask("find movies 1990-02")["results"], [])
        with self.assertRaises(ValueError):
            self.s.ask("summarize the second")

    def test_language_filter(self):
        hits = self.s.ask("find asteroid source:es")["results"]
        self.assertTrue(hits)
        self.assertTrue(all(self.bot.by_id[r["id"]]["language"] == "es" for r in hits))

    def test_compare(self):
        r = self.s.ask("compare DART HERA")
        self.assertTrue({"DART", "Dimorphos"} <= set(r["shared_names"]))
        self.assertEqual(len({s["publisher"] for s in r["sources"]}), 2)

    def test_export(self):
        with tempfile.TemporaryDirectory() as folder:
            s = Session(self.bot, Path(folder) / "report.json")
            s.ask("find films")
            path = s.ask("export")["text"]
            self.assertEqual(len(json.loads(Path(path).read_text())["results"]), 3)

    def test_offline_unknown_translation(self):
        with self.assertRaises(ValueError):
            self.bot.translator.translate("Unseen phrase", "en", "es")

    def test_short_language(self):
        self.assertEqual(detect("no")["language"], "unknown")

    def test_entities_and_spanish_analysis(self):
        r = self.bot.by_id["HOUSTON"]
        s = self.bot.analyze(" ".join(r["es"]))
        self.assertEqual(s["language"]["language"], "es")
        self.assertIn("Houston", s["entities"])
        self.assertNotIn("ESA", entities("Caesar"))

    def test_topic_drilldown(self):
        a = self.s.ask("topics nmf 2")
        self.assertEqual(a["topics"][0]["topic"], 2)
        with self.assertRaises(ValueError):
            self.s.ask("topics lda 99")

    def test_preference_isolation(self):
        self.s.ask("prefer business")
        hits = self.s.ask("find rates")["results"]
        self.assertTrue(hits)
        self.assertTrue(all(self.bot.meta[r["id"]]["desk"] == "business" for r in hits))
        self.assertIsNone(Session(self.bot).preference)

    def test_chart_export(self):
        with tempfile.TemporaryDirectory() as folder:
            s = Session(self.bot, Path(folder) / "report.json")
            path = Path(s.ask("chart nmf 2")["text"])
            self.assertEqual(path.read_bytes()[:4], b"\x89PNG")

    def test_spanish_query_finds_english_source(self):
        a = self.s.ask("buscar la tasa de fondos federales")
        self.assertIn(a["results"][0]["id"], ["RATECUT", "RATEHOLD"])
