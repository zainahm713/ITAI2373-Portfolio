"""Topic terms, dominant-topic groups and monthly shares for a dated corpus."""

import numpy as np
import pandas as pd
from config.settings import SEED, TOPICS
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


class TopicModeler:
    """Fit LDA on counts or NMF on TF-IDF. Retain source IDs with topic weights."""

    def __init__(self, method="lda", k=TOPICS):
        if method not in {"lda", "nmf"} or k < 1:
            raise ValueError("Use lda or nmf and k >= 1.")
        self.method, self.k = method, k

    def fit(self, rows):
        """Fit on English renderings so language does not define the clusters."""
        docs = [" ".join(r["en"]) for r in rows]
        vectorizer = (CountVectorizer if self.method == "lda" else TfidfVectorizer)(
            stop_words="english"
        )
        X = vectorizer.fit_transform(docs)
        if self.k > min(X.shape):
            raise ValueError("Too many topics for this collection.")
        model = (
            LatentDirichletAllocation(
                n_components=self.k, max_iter=30, random_state=SEED
            )
            if self.method == "lda"
            else NMF(
                n_components=self.k, init="nndsvda", max_iter=800, random_state=SEED
            )
        )
        weights = model.fit_transform(X)
        self.weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
        vocab = vectorizer.get_feature_names_out()
        self.terms = [vocab[np.argsort(-v)[:6]].tolist() for v in model.components_]
        self.table = pd.DataFrame(
            {
                "id": [r["id"] for r in rows],
                "month": [r["date"][:7] for r in rows],
                "topic": self.weights.argmax(axis=1) + 1,
                "weight": self.weights.max(axis=1),
            }
        )
        return self

    def evolution(self):
        """Return observed-month cluster proportions, with the denominator attached."""
        table = pd.crosstab(self.table.month, self.table.topic).reindex(
            columns=range(1, self.k + 1), fill_value=0
        )
        return table.div(table.sum(axis=1), axis=0).assign(articles=table.sum(axis=1))
