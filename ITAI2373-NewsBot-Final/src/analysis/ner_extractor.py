"""Small, transparent bilingual gazetteer for named entities in the demo domain."""

import re
from collections import Counter
from itertools import combinations

ALIASES = {
    "NASA": ("NASA",),
    "ESA": ("ESA",),
    "DART": ("DART",),
    "Hera": ("Hera",),
    "Dimorphos": ("Dimorphos",),
    "Didymos": ("Didymos",),
    "Titan": ("Titan", "Titán"),
    "Dragonfly": ("Dragonfly",),
    "Houston": ("Houston",),
    "Johnson Space Center": ("Johnson Space Center", "Centro Espacial Johnson"),
    "Terra": ("Terra",),
    "Federal Reserve": ("Federal Reserve", "Reserva Federal"),
    "Hubble": ("Hubble",),
    "Roman": ("Roman",),
    "Cygnus": ("Cygnus",),
    "Northrop Grumman": ("Northrop Grumman",),
    "Moon": ("Moon", "Luna"),
    "Cillian Murphy": ("Cillian Murphy",),
    "Michelle Yeoh": ("Michelle Yeoh",),
    "Academy Awards": ("Academy Awards", "Óscar"),
    "Milky Way": ("Milky Way", "Vía Láctea"),
    "Europa Clipper": ("Europa Clipper",),
    "Earth": ("Earth", "Tierra"),
    "International Space Station": (
        "International Space Station",
        "Estación Espacial Internacional",
    ),
}


def entities(text):
    """Match whole aliases without case differences; return canonical names."""
    return [
        k
        for k, forms in ALIASES.items()
        if any(
            re.search(r"(?<!\w)" + re.escape(f) + r"(?!\w)", text, re.I) for f in forms
        )
    ]


def co_mentions(rows):
    """Count a pair at most once per source brief."""
    counts = Counter()
    for row in rows:
        counts.update(combinations(sorted(entities(" ".join(row[row["language"]]))), 2))
    return [{"a": a, "b": b, "briefs": n} for (a, b), n in counts.most_common()]


def date_mentions(text):
    """Extract ISO dates and English/Spanish weekdays from arbitrary passages."""
    pattern = (
        r"\b(?:\d{4}-\d{2}-\d{2}|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday"
        r"|lunes|martes|miércoles|jueves|viernes|sábado|domingo)\b"
    )
    return list(dict.fromkeys(re.findall(pattern, text, flags=re.I)))
