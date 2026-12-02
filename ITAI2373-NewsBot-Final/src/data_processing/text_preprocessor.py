"""Common normalization for classification and archive queries."""

import re
import unicodedata


def clean(text):
    """Normalize Unicode, strip URLs and collapse whitespace. Keep accents and numbers."""
    if not isinstance(text, str):
        raise ValueError("Expected a text string.")
    text = re.sub(r"https?://\S+", " ", unicodedata.normalize("NFKC", text))
    return " ".join(text.split())
