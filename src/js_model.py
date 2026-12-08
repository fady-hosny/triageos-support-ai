"""A dependency-free re-implementation of the exported model.

This module is the specification the browser also implements (web/triage.js).
It exists so the exported JSON can be scored in Python exactly as the browser
scores it: if the two disagree, one of them is wrong and the parity test fails.

Nothing here imports scikit-learn. The tokeniser, the sublinear term frequency,
the L2 norm and the softmax are written out so they can be compared line by line
with the JavaScript.
"""
from __future__ import annotations

import base64
import math
import re

# Same rule as scikit-learn's default token_pattern r"(?u)\b\w\w+\b": a maximal
# run of word characters at least two characters long.
TOKEN_RE = re.compile(r"\w{2,}", re.UNICODE)

_DTYPES = {"int8": ("b", 1), "int16": ("h", 2)}


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


def features(text: str, max_n: int = 2) -> dict[str, float]:
    """Raw term counts for unigrams (and bigrams when max_n >= 2)."""
    toks = tokenize(text)
    counts: dict[str, float] = {}
    for t in toks:
        counts[t] = counts.get(t, 0.0) + 1.0
    if max_n >= 2:
        for a, b in zip(toks, toks[1:]):
            key = a + " " + b
            counts[key] = counts.get(key, 0.0) + 1.0
    return counts


class ExportedModel:
    """Loads the JSON that ships to the browser and scores text with it."""

    def __init__(self, spec: dict):
        self.spec = spec
        self.classes: list[str] = spec["classes"]
        self.vocab: list[str] = spec["vocab"]
        self.index = {f: i for i, f in enumerate(self.vocab)}
        self.idf: list[float] = spec["idf"]
        self.bias: list[float] = spec["bias"]
        self.scale: float = spec["weight_scale"]
        dtype = spec.get("weight_dtype", "int16")
        code, width = _DTYPES[dtype]
        raw = base64.b64decode(spec["weights_b64"])
        import array
        arr = array.array(code)
        arr.frombytes(raw)
        n_feat = len(self.vocab)
        self.weights = [arr[c * n_feat:(c + 1) * n_feat] for c in range(len(self.classes))]

    # -- inference ---------------------------------------------------------
    def vector(self, text: str) -> dict[int, float]:
        """TF-IDF over the exported vocabulary only, L2-normalised."""
        counts = features(text, max_n=self.spec["features"]["max_n"])
        vec: dict[int, float] = {}
        for feat, tf in counts.items():
            j = self.index.get(feat)
            if j is None:
                continue
            vec[j] = (1.0 + math.log(tf)) * self.idf[j]
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm > 0:
            for j in vec:
                vec[j] /= norm
        return vec

    def logits(self, text: str) -> list[float]:
        vec = self.vector(text)
        out = list(self.bias)
        for c, row in enumerate(self.weights):
            s = out[c]
            for j, v in vec.items():
                s += row[j] * self.scale * v
            out[c] = s
        return out

    def predict(self, text: str, top_k: int = 5) -> dict:
        logits = self.logits(text)
        m = max(logits)
        exps = [math.exp(z - m) for z in logits]
        total = sum(exps)
        probs = [e / total for e in exps]
        order = sorted(range(len(probs)), key=lambda i: -probs[i])[:top_k]
        return {
            "intent": self.classes[order[0]],
            "confidence": probs[order[0]],
            "top": [{"intent": self.classes[i], "probability": probs[i]} for i in order],
        }
