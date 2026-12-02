"""Small, inspectable retrieval evaluation using prewritten relevant document IDs."""

import numpy as np


def evaluate_search(bot, judgments, method, expanded):
    """Evaluate hit@1, recall@3 and reciprocal rank truncated at three."""
    cases = []
    for query, relevant in judgments:
        ids = [r["id"] for r in bot.search(query, method=method, expanded=expanded)]
        slots = [i + 1 for i, x in enumerate(ids) if x in relevant]
        cases.append(
            {
                "query": query,
                "relevant": relevant,
                "returned": ids,
                "hit1": int(ids[0] in relevant),
                "recall3": len(slots) / len(relevant),
                "rr3": 1 / min(slots) if slots else 0,
            }
        )
    return {
        "mean": {
            k: round(float(np.mean([c[k] for c in cases])), 4)
            for k in ["hit1", "recall3", "rr3"]
        },
        "cases": cases,
    }
