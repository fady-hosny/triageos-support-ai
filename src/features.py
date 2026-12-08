"""The one feature definition used by training, evaluation and the export."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from config import FEATURES


def make_vectorizer() -> TfidfVectorizer:
    """Word 1-2 gram TF-IDF: sublinear term frequency, L2 norm, min_df=2.

    Why this and not embeddings: the weights are readable (you can list the top
    words behind any intent), it trains in seconds on a laptop, and it exports to
    a compact table a browser can multiply without a server. The cost is that it
    cannot generalise across wording the way a transformer does; reports/metrics.md
    measures what that costs on the held-out split.
    """
    return TfidfVectorizer(dtype=np.float32, **FEATURES)
