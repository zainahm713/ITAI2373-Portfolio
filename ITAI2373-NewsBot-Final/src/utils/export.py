"""Atomic JSON report exports."""

import json
import os
import tempfile
from pathlib import Path


def save_json(data, path):
    """Replace the destination only after the complete UTF-8 report is written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        tmp = f.name
        try:
            json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            os.unlink(tmp)
            raise
    os.replace(tmp, path)
    return str(path)
