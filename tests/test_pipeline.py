"""Fast checks a reviewer can run: `make test` (no network, no retraining)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import INTENT_TO_QUEUE, QUEUES  # noqa: E402
from js_model import ExportedModel, features  # noqa: E402
from preprocess import clean_text  # noqa: E402


def test_taxonomy_has_no_duplicates():
    assigned = [i for intents in QUEUES.values() for i in intents]
    assert len(assigned) == len(set(assigned)) == 77
    assert set(assigned) == set(INTENT_TO_QUEUE)


def test_clean_text_rules():
    assert clean_text("  My   CARD\nwas charged  ") == "my card was charged"
    assert clean_text("الشَّرِكَة") == "الشركه"
    assert clean_text(None) == ""


def test_tokenizer_matches_sklearn_on_a_sample():
    """The hand-written tokeniser must produce the same term counts as sklearn."""
    from sklearn.feature_extraction.text import CountVectorizer
    samples = ["my card was declined twice", "why is my transfer still pending?",
               "I cannot verify my identity on the app"]
    vec = CountVectorizer(ngram_range=(1, 2), min_df=1, token_pattern=r"(?u)\b\w\w+\b")
    X = vec.fit_transform([clean_text(s) for s in samples])
    names = vec.get_feature_names_out()
    for row, text in zip(X.toarray(), samples):
        mine = features(clean_text(text))
        for j, name in enumerate(names):
            assert abs(row[j] - mine.get(name, 0.0)) < 1e-9, (name, row[j], mine.get(name))


@pytest.mark.skipif(not (ROOT / "web" / "model.js").exists(), reason="run make export first")
def test_exported_model_matches_measured_accuracy():
    metrics = json.loads((ROOT / "artifacts" / "metrics.json").read_text())
    exported = json.loads((ROOT / "artifacts" / "export_metrics.json").read_text())
    assert abs(exported["accuracy"] - metrics["intent"]["accuracy"]) < 1e-9


@pytest.mark.skipif(not (ROOT / "web" / "model.js").exists(), reason="run make export first")
def test_exported_model_scores_sane_probabilities():
    spec = json.loads(subprocess.run(
        ["node", "-e", "const s=require('./web/model.js');console.log(JSON.stringify(s))"],
        cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    model = ExportedModel(spec)
    for text in ["my card is blocked", "why has my transfer not arrived"]:
        pred = model.predict(text, top_k=3)
        assert pred["intent"] in spec["classes"]
        assert 0.0 <= pred["confidence"] <= 1.0
        assert abs(sum(t["probability"] for t in pred["top"]) - 1.0) <= 1.0
