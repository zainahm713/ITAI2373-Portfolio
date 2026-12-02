"""Validate a bilingual archive before exposing its records to the application."""

import json
from datetime import date

from config.settings import ARCHIVE


def load_archive(path=ARCHIVE):
    """Load unique, dated records with aligned source and translation sentences."""
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError("The archive needs a nonempty list of records.")
    identifiers = set()
    for r in rows:
        required = ("id", "date", "source", "url", "language", "title")
        if not isinstance(r, dict) or any(
            not isinstance(r.get(k), str) or not r[k].strip() for k in required
        ):
            raise ValueError(
                "Each brief needs an ID, date, source, URL, language and title."
            )
        if any(not isinstance(r.get(lang), list) for lang in ("en", "es")):
            raise ValueError("Use lists of English and Spanish sentences.")
        if r["id"] in identifiers or r["language"] not in {"en", "es"}:
            raise ValueError("Duplicate article ID or unsupported source language.")
        identifiers.add(r["id"])
        date.fromisoformat(r["date"])
        if (
            not r["url"].startswith("https://")
            or not r["en"]
            or len(r["en"]) != len(r["es"])
        ):
            raise ValueError(
                "A source URL and aligned bilingual sentences are required."
            )
        if any(
            not isinstance(s, str) or not s.strip()
            for lang in ("en", "es")
            for s in r[lang]
        ):
            raise ValueError("Empty sentence.")
    return rows
