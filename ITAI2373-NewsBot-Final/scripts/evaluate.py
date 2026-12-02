"""Regenerate verification outputs, plots and source-linked conversation traces."""

import json
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from config.settings import RESULTS, ROOT
from src.analysis.ner_extractor import co_mentions
from src.conversation.query_processor import NewsBot, Session
from src.language_models.summarizer import extract
from src.multilingual.language_detector import detect
from src.utils.evaluation import evaluate_search
from src.utils.export import save_json
from src.utils.visualization import plot_monthly, plot_topics


def run():
    """Evaluate the frozen archive and save evidence for every reported measure."""
    t = perf_counter()
    bot = NewsBot()
    start = perf_counter() - t
    judgments = json.loads((ROOT / "data/raw/search_judgments.json").read_text())
    retrieval = {
        name: evaluate_search(bot, judgments, method, expanded)
        for name, method, expanded in [
            ("tfidf", "lexical", False),
            ("minilm", "semantic", False),
            ("minilm_expanded", "semantic", True),
        ]
    }
    records = []
    for r in bot.rows:
        lang = detect(" ".join(r[r["language"]]))
        summary = extract(r, bot.encoder)
        records.append(
            {
                "id": r["id"],
                "date": r["date"],
                "source_language": r["language"],
                "detected": lang["language"],
                "language_score": lang["score"],
                "source_match": summary["text"] in r[r["language"]],
                "sentence": summary["sentence"],
                "summary": summary["text"],
                **bot.meta[r["id"]],
            }
        )
    frame = pd.DataFrame(records)
    frame.to_csv(RESULTS / "brief_analysis.csv", index=False)
    monthly = frame.groupby(frame.date.str[:7]).agg(
        articles=("id", "size"), mean_compound=("compound", "mean")
    )
    monthly.to_csv(RESULTS / "monthly_sentiment.csv")
    fig = plot_monthly(monthly)
    fig.savefig(RESULTS / "tone.png", dpi=140)
    plt.close(fig)
    for key, model in bot.topics.items():
        model.table.to_csv(RESULTS / (key + "_assignments.csv"), index=False)
        model.evolution().to_csv(RESULTS / (key + "_monthly.csv"))
        fig = plot_topics(model)
        fig.savefig(RESULTS / (key + ".png"), dpi=140)
        plt.close(fig)
    edges = co_mentions(bot.rows)
    pd.DataFrame(edges).to_csv(RESULTS / "co_mentions.csv", index=False)
    session = Session(bot, RESULTS / "example_export.json")
    trace = []
    for q in [
        "find asteroid impact",
        "summarize the second one",
        "now in Spanish",
        "compare DART HERA",
        "topics nmf 2",
        "insights",
        "export",
    ]:
        result = session.ask(q)
        if q == "export":
            result = {"file": "data/results/example_export.json"}
        trace.append({"question": q, "answer": result})
    save_json(trace, RESULTS / "demo.json")
    metrics = {
        "index_build_seconds": round(start, 3),
        "archive": len(frame),
        "language_correct": int((frame.detected == frame.source_language).sum()),
        "traceable_summaries": int(frame.source_match.sum()),
        "retrieval": retrieval,
        "topics": {k: v.terms for k, v in bot.topics.items()},
        "entity_pairs": len(edges),
    }
    save_json(metrics, RESULTS / "evaluation.json")
    print("Retrieved:", {k: v["mean"] for k, v in retrieval.items()})
    print(
        "Language:",
        metrics["language_correct"],
        "Summary:",
        metrics["traceable_summaries"],
    )


if __name__ == "__main__":
    run()
