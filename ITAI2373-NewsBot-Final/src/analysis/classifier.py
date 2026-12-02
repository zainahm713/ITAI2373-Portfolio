"""Hierarchical desk classification with cross-validated probability calibration."""

import joblib
from config.settings import MODELS, SEED
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from src.data_processing.feature_extractor import classifier_features

PARENT = {
    "business": "public affairs",
    "politics": "public affairs",
    "sport": "culture and leisure",
    "entertainment": "culture and leisure",
    "tech": "science and technology",
}


def new_classifier():
    """Build TF-IDF + LinearSVC with sigmoid calibration fitted on training folds."""
    base = make_pipeline(classifier_features(), LinearSVC(random_state=SEED))
    return CalibratedClassifierCV(base, cv=3, method="sigmoid", ensemble=False)


def load_classifier():
    """Load the project's locally trained model; use only trusted model files."""
    return joblib.load(MODELS / "classifier.joblib")


def classify(model, text):
    """Return the highest probability desk, its editorial parent and confidence."""
    if not text.strip():
        raise ValueError("Enter a nonempty article.")
    p = model.predict_proba([text])[0]
    label = str(model.classes_[p.argmax()])
    return {
        "desk": label,
        "section": PARENT[label],
        "confidence": round(float(p.max()), 4),
    }
