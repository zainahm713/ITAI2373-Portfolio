"""Rebuild the classifier and metrics from the pinned BBC CSV; run as python -m scripts.train."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from urllib.request import urlopen

import joblib
import numpy as np
import pandas as pd
from config.settings import MODELS, RESULTS, SEED
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import train_test_split
from src.analysis.classifier import new_classifier
from src.data_processing.text_preprocessor import clean

URL = "https://storage.googleapis.com/learning-datasets/bbc-text.csv"
SHA = "fdaee0f7451cd8db2709d00e992886fe1c387ee332b8c7b7c1554ed3d3e3382e"


def train(path):
    """Deduplicate before stratification; save held-out metrics and confusion counts."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected dataset checksum. Use the documented snapshot.")
    frame = pd.read_csv(path).dropna(subset=["text", "category"])
    frame["text"] = frame.text.map(clean)
    frame = frame[frame.text.str.len() >= 150].drop_duplicates("text")
    tr, te = train_test_split(
        frame, test_size=0.25, stratify=frame.category, random_state=SEED
    )
    clf = new_classifier().fit(tr.text, tr.category)
    probs = clf.predict_proba(te.text)
    pred = clf.classes_[np.argmax(probs, axis=1)]
    metrics = {
        "input_rows": 2225,
        "usable": len(frame),
        "train": len(tr),
        "test": len(te),
        "correct": int(np.sum(pred == te.category)),
        "accuracy": accuracy_score(te.category, pred),
        "macro_f1": f1_score(te.category, pred, average="macro"),
        "log_loss": log_loss(te.category, probs),
        "classes": clf.classes_.tolist(),
        "confusion": confusion_matrix(te.category, pred, labels=clf.classes_).tolist(),
        "classification_report": classification_report(
            te.category, pred, output_dict=True
        ),
    }
    joblib.dump(clf, MODELS / "classifier.joblib", compress=3)
    (RESULTS / "classification.json").write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.csv:
        m = train(args.csv)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bbc.csv"
            with urlopen(URL, timeout=60) as handle:
                path.write_bytes(handle.read())
            m = train(path)
    print(
        {
            k: m[k]
            for k in ["usable", "train", "test", "correct", "accuracy", "macro_f1"]
        }
    )
