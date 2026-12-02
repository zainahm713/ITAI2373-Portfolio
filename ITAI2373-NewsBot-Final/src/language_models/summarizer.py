"""Select a source sentence and retain its position for audit and translation."""

import numpy as np


def extract(row, encoder, query=""):
    """Choose the sentence closest to the question, or the document centroid."""
    vectors = encoder.encode(row["en"])
    reference = encoder.encode([query])[0] if query else vectors.mean(axis=0)
    index = int(np.argmax(vectors @ reference))
    return {
        "id": row["id"],
        "sentence": index + 1,
        "text": row[row["language"]][index],
        "language": row["language"],
        "url": row["url"],
    }
