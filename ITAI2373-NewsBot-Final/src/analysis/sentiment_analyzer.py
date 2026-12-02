"""English VADER scoring, including English renderings of Spanish briefs."""

from functools import lru_cache

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


@lru_cache(maxsize=1)
def analyzer():
    """Create one reusable lexicon and rule-based scorer."""
    return SentimentIntensityAnalyzer()


def score(text):
    """Use the standard positive and negative thresholds for compound sentiment."""
    value = analyzer().polarity_scores(text)["compound"]
    label = "positive" if value >= 0.05 else "negative" if value <= -0.05 else "neutral"
    return {"compound": value, "tone": label}
