"""Context generation from counted evidence and explicit source links."""

from collections import Counter


def insights(ordered):
    """Describe the returned sample with transparent counts."""
    if not ordered:
        return "No matching articles."
    counts = Counter(r["source"] for r in ordered)
    publishers = ", ".join(f"{k} ({v})" for k, v in counts.most_common())
    dates = sorted(r["date"] for r in ordered)
    return f"{len(ordered)} briefs from {publishers}. Source dates span {dates[0]} to {dates[-1]}."
