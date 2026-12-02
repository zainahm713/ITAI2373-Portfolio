"""Reproducible language ID with uncertainty visible in the result."""

from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException

DetectorFactory.seed = 42


def detect(text):
    """Return a language and model score; abstain on very short inputs."""
    if len(text.strip()) < 15:
        return {"language": "unknown", "score": 0.0}
    try:
        guess = detect_langs(text)[0]
    except LangDetectException:
        return {"language": "unknown", "score": 0.0}
    return {"language": guess.lang, "score": round(guess.prob, 4)}
