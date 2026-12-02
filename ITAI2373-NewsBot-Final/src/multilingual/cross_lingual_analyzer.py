"""Compare two source records on common English text while retaining provenance."""

from src.analysis.ner_extractor import entities


def compare(a, b):
    """Expose the intersection of mentioned names and a lead from each original."""
    names = [set(entities(" ".join(r["en"]))) for r in (a, b)]
    return {
        "shared_names": sorted(names[0] & names[1]),
        "sources": [
            {
                "id": r["id"],
                "publisher": r["source"],
                "date": r["date"],
                "language": r["language"],
                "lead": r[r["language"]][0],
                "url": r["url"],
            }
            for r in (a, b)
        ],
    }
