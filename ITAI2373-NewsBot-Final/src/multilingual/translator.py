"""Offline aligned translations for known briefs; opt-in service for other text."""

import html
import json
import urllib.parse
import urllib.request


class Translator:
    """Reuse corpus sentence pairs in either direction without sending a request."""

    def __init__(self, rows, live=False):
        self.live = live
        self.memory = {}
        for row in rows:
            for a, b in [("en", "es"), ("es", "en")]:
                for source, target in zip(row[a], row[b]):
                    self.memory[(a, b, source)] = target
                self.memory[(a, b, " ".join(row[a]))] = " ".join(row[b])

    def translate(self, text, source, target):
        """Return text and method. An uncached network call requires live=True."""
        if not text.strip() or {source, target} - {"en", "es"}:
            raise ValueError("Supply nonempty English or Spanish text.")
        if source == target:
            return {"text": text, "method": "original"}
        key = source, target, text
        if key in self.memory:
            return {"text": self.memory[key], "method": "aligned corpus"}
        if not self.live:
            raise ValueError(
                "No aligned translation. Use --live-translation for new public text."
            )
        if len(text.encode("utf-8")) > 500:
            raise ValueError(
                "Live translation accepts at most 500 UTF-8 bytes per request."
            )
        params = urllib.parse.urlencode({"q": text, "langpair": source + "|" + target})
        try:
            with urllib.request.urlopen(
                "https://api.mymemory.translated.net/get?" + params, timeout=12
            ) as r:
                data = json.load(r)
            if str(data.get("responseStatus")) != "200" or data.get("quotaFinished"):
                raise ValueError("Translation service unavailable or quota exceeded.")
            result = html.unescape(data["responseData"]["translatedText"])
            if not result.strip():
                raise ValueError("Translation service returned empty text.")
        except (OSError, KeyError, json.JSONDecodeError) as exc:
            raise ValueError(
                "Live translation failed. Try an archived passage."
            ) from exc
        return {"text": result, "method": "MyMemory live"}
