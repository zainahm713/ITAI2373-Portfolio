"""Consistent human-readable CLI formatting for traceable results."""

import json


def format_answer(answer):
    """Format search results, source-linked answers, or structured diagnostics."""
    if "results" in answer:
        lines = [
            f"{i}. [{r['id']}] {r['title']} ({r['date']})"
            for i, r in enumerate(answer["results"], 1)
        ]
        if "summary" in answer:
            lines.append(format_answer(answer["summary"]))
        return "\n".join(lines) or "No results match the filters."
    if "text" in answer:
        return "\n".join(str(x) for x in (answer["text"], answer.get("url")) if x)
    return json.dumps(answer, indent=2, ensure_ascii=False)
