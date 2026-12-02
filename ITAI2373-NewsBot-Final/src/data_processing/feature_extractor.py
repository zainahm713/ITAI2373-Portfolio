"""Midterm-style word and phrase features."""

from sklearn.feature_extraction.text import TfidfVectorizer

from src.data_processing.text_preprocessor import clean


def normalized(text):
    """Prepare lowercase features consistently at train and prediction time."""
    return clean(text).lower()


def classifier_features():
    """Fit the vocabulary inside each training fold to avoid test leakage."""
    return TfidfVectorizer(
        preprocessor=normalized,
        lowercase=False,
        strip_accents=None,
        stop_words="english",
        max_features=16000,
        sublinear_tf=True,
        ngram_range=(1, 2),
    )
