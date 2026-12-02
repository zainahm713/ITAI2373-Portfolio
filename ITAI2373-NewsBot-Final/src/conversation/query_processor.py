"""One shared index, with isolated conversation state for each reader."""

import re
from datetime import date, timedelta
from pathlib import Path

from config.settings import ARCHIVE
from sklearn.feature_extraction.text import TfidfVectorizer

from src.analysis.classifier import classify, load_classifier
from src.analysis.ner_extractor import date_mentions, entities
from src.analysis.sentiment_analyzer import score
from src.analysis.topic_modeler import TopicModeler
from src.data_processing.data_validator import load_archive
from src.language_models.embeddings import Encoder
from src.language_models.generator import insights
from src.language_models.summarizer import extract
from src.multilingual.cross_lingual_analyzer import compare
from src.multilingual.language_detector import detect
from src.multilingual.translator import Translator
from src.utils.export import save_json

from .intent_classifier import intent

EXPANSIONS = {
    "borrowing": "interest rates loans",
    "cinema": "movie film",
    "collision": "asteroid impact",
    "borrowers": "interest rates",
    "hiring": "employment recruiting applicants",
    "préstamos": "borrowing interest rates",
    "películas": "movies films",
    "asteroide": "asteroid orbit",
}
ORDINALS = {
    "first": 0,
    "second": 1,
    "third": 2,
    "primero": 0,
    "segundo": 1,
    "tercero": 2,
}
HELP = (
    "Find films, show positive tech stories, summarize the second one, now in Spanish, "
    "compare DART HERA, topics nmf 2, chart nmf 2, prefer tech, prefer all, insights, export. Use source:es or YYYY-MM in a search."
)


class NewsBot:
    """Build a CPU retrieval index and load classification and analysis components."""

    def __init__(self, path=ARCHIVE, live=False):
        self.rows = load_archive(path)
        self.by_id = {r["id"]: r for r in self.rows}
        self.encoder = Encoder()
        self.classifier = load_classifier()
        self.translator = Translator(self.rows, live)
        self.docs = [" ".join(r["en"]) for r in self.rows]
        self.index = self.encoder.encode(self.docs)
        self.lex = TfidfVectorizer(stop_words="english")
        self.lex_index = self.lex.fit_transform(self.docs)
        self.spanish_lex = TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 2))
        self.spanish_index = self.spanish_lex.fit_transform(
            [" ".join(r["es"]) for r in self.rows]
        )
        self.meta = {
            r["id"]: {**classify(self.classifier, d), **score(d)}
            for r, d in zip(self.rows, self.docs)
        }
        self.topics = {
            name: TopicModeler(name).fit(self.rows) for name in ["lda", "nmf"]
        }

    def analyze(self, text):
        """Analyze English or translatable Spanish input; preserve its original names."""
        language = detect(text)
        if language["language"] not in {"en", "es"}:
            raise ValueError("Enter a longer English or Spanish passage.")
        pivot = self.translator.translate(text, language["language"], "en")
        return {
            "language": language,
            "pivot_method": pivot["method"],
            **classify(self.classifier, pivot["text"]),
            **score(pivot["text"]),
            "entities": entities(text),
            "date_mentions": date_mentions(text),
        }

    def search(
        self,
        query,
        k=3,
        method="semantic",
        expanded=True,
        allowed=None,
        query_language="en",
    ):
        """Rank candidates by cosine similarity. Allow lexical or semantic retrieval."""
        if method not in {"semantic", "lexical"} or k < 1:
            raise ValueError("Invalid retrieval settings.")
        if not query.strip():
            raise ValueError("Enter search terms.")
        if query_language not in {"en", "es"}:
            raise ValueError("Choose English or Spanish.")
        if query_language == "es" and self.translator.live:
            query = self.translator.translate(query, "es", "en")["text"]
            query_language = "en"
        if expanded and query_language == "en":
            extra = " ".join(
                value
                for word, value in EXPANSIONS.items()
                if re.search(r"\b" + re.escape(word) + r"\b", query, re.I)
            )
            query = (query + " " + extra).strip()
        if query_language == "es":
            sims = (
                (self.spanish_index @ self.spanish_lex.transform([query]).T)
                .toarray()
                .ravel()
            )
        elif method == "lexical":
            sims = (self.lex_index @ self.lex.transform([query]).T).toarray().ravel()
        else:
            sims = self.index @ self.encoder.encode([query])[0]
        ordered = sorted(
            range(len(sims)), key=lambda i: (-float(sims[i]), self.rows[i]["id"])
        )
        return [
            {**self.rows[i], "similarity": round(float(sims[i]), 4)}
            for i in ordered
            if allowed is None or self.rows[i]["id"] in allowed
        ][:k]


class Session:
    """Keep ranked results, current selection, search terms and last sentence."""

    def __init__(self, bot, export_path="newsbot_export.json"):
        self.bot, self.export_path = bot, export_path
        self.results = []
        self.selected = None
        self.sentence = None
        self.query = ""
        self.preference = None

    def _select(self, q):
        for word, n in ORDINALS.items():
            if re.search(r"\b" + word + r"\b", q.lower()):
                if n >= len(self.results):
                    raise ValueError(
                        "That result position is unavailable. Run a search first."
                    )
                return self.results[n]
        for token in q.upper().split():
            if token in self.bot.by_id:
                return self.bot.by_id[token]
        if self.selected is not None:
            return self.selected
        if self.results:
            return self.results[0]
        raise ValueError("Search first or give an article ID.")

    def ask(self, text):
        """Process a question and return structured output with article IDs and links."""
        q = text.strip()
        action = intent(q)
        if action == "help":
            return {"text": HELP}
        if action == "preference":
            value = q.lower().removeprefix("prefer").strip()
            if value not in set(self.bot.classifier.classes_) | {"all"}:
                raise ValueError("Choose a BBC desk or all.")
            self.preference = None if value == "all" else value
            return {"text": "Preferred desk: " + value}
        if action == "chart":
            import matplotlib.pyplot as plt

            from src.utils.visualization import plot_topics

            method = "nmf" if "nmf" in q.lower() else "lda"
            numbers = re.findall(r"\d+", q)
            fig = plot_topics(
                self.bot.topics[method], int(numbers[0]) if numbers else None
            )
            target = Path(self.export_path).with_suffix(".png")
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                fig.savefig(target, dpi=140)
            finally:
                plt.close(fig)
            return {"text": str(target)}
        if action == "search":
            candidates = self.bot.rows
            if self.preference and not any(
                re.search(r"\b" + d + r"\b", q, re.I)
                for d in self.bot.classifier.classes_
            ):
                candidates = [
                    r
                    for r in candidates
                    if self.bot.meta[r["id"]]["desk"] == self.preference
                ]
            month = re.search(r"\b\d{4}-\d{2}\b", q)
            if month:
                candidates = [r for r in candidates if r["date"].startswith(month[0])]
            if "this week" in q.lower():
                start = date.today() - timedelta(days=date.today().weekday())
                candidates = [
                    r
                    for r in candidates
                    if start <= date.fromisoformat(r["date"]) <= date.today()
                ]
            for field, labels in [
                ("tone", ["positive", "negative", "neutral"]),
                ("desk", list(self.bot.classifier.classes_)),
            ]:
                for val in labels:
                    if re.search(r"\b" + re.escape(val) + r"\b", q, re.I):
                        candidates = [
                            r
                            for r in candidates
                            if self.bot.meta[r["id"]][field] == val
                        ]
            lang = re.search(r"source:(en|es)\b", q, re.I)
            if lang:
                candidates = [r for r in candidates if r["language"] == lang[1].lower()]
            terms = re.sub(
                r"^(find|search|show|buscar|encuentra|muestra)\s+", "", q, flags=re.I
            )
            composite = re.split(
                r"\s+(?:and|then)\s+(?:summarize|summarise)\b", terms, flags=re.I
            )
            self.query = composite[0].strip() or q
            spanish_prefix = bool(re.match(r"^(buscar|encuentra|muestra)\b", q, re.I))
            language = (
                "es"
                if spanish_prefix or detect(self.query)["language"] == "es"
                else "en"
            )
            self.results = self.bot.search(
                self.query,
                allowed={r["id"] for r in candidates},
                query_language=language,
            )
            self.selected = self.sentence = None
            result = {
                "results": [
                    {k: r[k] for k in ["id", "date", "title", "url", "similarity"]}
                    for r in self.results
                ]
            }
            if len(composite) > 1 and self.results:
                result["summary"] = self.ask("summarize " + composite[1])
            return result
        if action == "topics":
            method = "nmf" if "nmf" in q.lower() else "lda"
            tm = self.bot.topics[method]
            nums = re.findall(r"\d+", q)
            indices = [int(nums[0]) - 1] if nums else list(range(tm.k))
            if any(i < 0 or i >= tm.k for i in indices):
                raise ValueError("Topic number outside model range.")
            return {
                "method": method,
                "topics": [
                    {
                        "topic": i + 1,
                        "terms": tm.terms[i],
                        "articles": tm.table.loc[
                            tm.table.topic == i + 1, "id"
                        ].tolist(),
                    }
                    for i in indices
                ],
            }
        if action == "compare":
            ids = [v for v in q.upper().split()[1:] if v in self.bot.by_id]
            if len(ids) != 2 or ids[0] == ids[1]:
                raise ValueError(
                    "Give two different IDs, for example compare DART HERA."
                )
            return compare(*(self.bot.by_id[v] for v in ids))
        if action == "insights":
            return {"text": insights(self.results)}
        if action == "export":
            return {
                "text": save_json(
                    {
                        "query": self.query,
                        "results": self.results,
                        "selected": self.selected and self.selected["id"],
                        "sentence": self.sentence,
                    },
                    self.export_path,
                )
            }
        row = self._select(q)
        if (
            action == "summary"
            or self.selected is None
            or self.selected["id"] != row["id"]
            or self.sentence is None
        ):
            evidence = extract(row, self.bot.encoder, self.query)
            self.selected, self.sentence = row, evidence["sentence"]
        lang = row["language"]
        target = (
            "es"
            if re.search("spanish|español", q, re.I)
            else "en"
            if re.search("english|inglés", q, re.I)
            else lang
        )
        original = row[lang][self.sentence - 1]
        return {
            **self.bot.translator.translate(original, lang, target),
            "language": target,
            "id": row["id"],
            "sentence": self.sentence,
            "url": row["url"],
        }
