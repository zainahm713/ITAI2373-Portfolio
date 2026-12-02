"""Deterministic intent routing with explicit commands for reproducible demos."""

import re


def intent(text):
    """Give selection and translation follow-ups priority over ordinary searches."""
    q = text.strip().lower()
    if not q:
        return "help"
    if q.startswith(("find ", "search ", "show ", "buscar ", "encuentra ", "muestra ")):
        return "search"
    for name, pattern in [
        ("help", r"^(help|\?)$"),
        ("topics", r"^topics?\b"),
        ("compare", r"^compare\b"),
        ("preference", r"^prefer\b"),
        ("chart", r"^chart\b"),
        ("export", r"^export\b"),
        ("insights", r"^(insights|overview|what did you find)"),
        ("summary", r"\b(summarize|summarise|summary|resume|resumen)\b"),
        ("translate", r"\b(spanish|español|english|inglés|translate)\b"),
    ]:
        if re.search(pattern, q):
            return name
    return "search"
