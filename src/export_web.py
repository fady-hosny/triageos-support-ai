"""Export the frozen model to a single JavaScript file the demo loads.

Run:  python3 src/export_web.py

Writes
  web/model.js                 the whole model, the taxonomy, the policy and the
                               measured metrics, as one script the page loads
                               with a <script> tag (no fetch, no server, no CDN)
  artifacts/export_metrics.json  what the exported file itself scores on the test
                               split, measured with the same code path the browser
                               uses (src/js_model.py)

Why quantise: the weight matrix is 77 classes x 10,292 features. Storing it as
int16 scaled by one constant keeps the file at ~2.4 MB and changes no prediction
on the test split; the exact scores are in artifacts/export_metrics.json.
"""
from __future__ import annotations

import base64
import json
from datetime import datetime, timezone

import joblib
import numpy as np

from config import ARTIFACTS, INTENT_TO_QUEUE, QUEUES, WEB
from js_model import ExportedModel
from policy import POLICY
from preprocess import load_test


def build_spec(bundle) -> dict:
    vectorizer, model = bundle["vectorizer"], bundle["model"]
    features = vectorizer.get_feature_names_out()
    idf = vectorizer.idf_.astype(np.float32)
    coef = model.coef_.astype(np.float32)
    bias = model.intercept_.astype(np.float32)

    scale = float(np.abs(coef).max()) / 32767.0
    quantised = np.clip(np.round(coef / scale), -32767, 32767).astype(np.int16)

    return {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "classes": [str(c) for c in model.classes_],
        "vocab": [str(f) for f in features],
        "idf": [round(float(v), 6) for v in idf],
        "bias": [round(float(v), 6) for v in bias],
        "weight_scale": scale,
        "weight_dtype": "int16",
        "weights_b64": base64.b64encode(quantised.tobytes()).decode(),
        "features": {"max_n": 2, "sublinear_tf": True, "norm": "l2"},
        "gate": {"threshold": bundle["gate"]["threshold"]},
        "taxonomy": {
            "intent_to_queue": INTENT_TO_QUEUE,
            "queues": {q: {"intents": intents, **POLICY[q]} for q, intents in QUEUES.items()},
        },
    }


def build_samples(n_per_queue: int = 1, max_chars: int = 130) -> list[dict]:
    """A few real held-out tickets to prefill the textarea.

    Chosen for a spread across queues and short enough to read at a glance; the
    page labels them as test-split examples, not as a benchmark.
    """
    test_df = load_test()
    out, seen = [], set()
    for _, row in test_df.sort_values("text", key=lambda s: s.str.len(), kind="stable").iterrows():
        q = row["queue"]
        if q in seen or len(row["text"]) > max_chars:
            continue
        seen.add(q)
        out.append({"text": row["text"], "intent": row["intent"], "queue": q})
        if len(out) >= len(QUEUES) * n_per_queue:
            break
    return out


def main() -> int:
    WEB.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(ARTIFACTS / "models.joblib")
    spec = build_spec(bundle)

    metrics = json.loads((ARTIFACTS / "metrics.json").read_text())
    spec["measured"] = {
        "generated_at": metrics["generated_at"],
        "dataset": metrics["dataset"],
        "model": metrics["model"],
        "intent": metrics["intent"],
        "queue": metrics["queue"],
        "gate": metrics["gate"],
        "near_duplicate": metrics["near_duplicate"],
        "worst_intents": metrics["worst_intents"][:5],
        "confusions": metrics["confusions"][:6],
        "per_queue": metrics["queue"]["per_queue"],
        "train_rows": metrics["dataset"]["train_rows"],
    }
    spec["samples"] = build_samples()
    parity_path = ARTIFACTS / "parity.json"
    if parity_path.exists():
        parity = json.loads(parity_path.read_text())
        spec["parity"] = {"rows": parity["parity_rows"], "mismatches": parity["intent_mismatches"],
                          "max_probability_difference": parity["max_probability_difference"]}

    # ---- score the exported file with the same code path the browser uses ---
    model = ExportedModel(spec)
    test_df = load_test()
    correct = top3 = 0
    for text, gold in zip(test_df["text"], test_df["intent"]):
        pred = model.predict(text, top_k=3)
        correct += pred["intent"] == gold
        top3 += any(t["intent"] == gold for t in pred["top"])
    n = len(test_df)
    export_metrics = {
        "n": n,
        "accuracy": correct / n,
        "top3_accuracy": top3 / n,
        "matches_sklearn_accuracy": abs(correct / n - metrics["intent"]["accuracy"]) < 1e-9,
        "sklearn_accuracy": metrics["intent"]["accuracy"],
        "weight_dtype": spec["weight_dtype"],
        "n_features": len(spec["vocab"]),
        "n_classes": len(spec["classes"]),
    }
    (ARTIFACTS / "export_metrics.json").write_text(json.dumps(export_metrics, indent=2))

    payload = json.dumps(spec, separators=(",", ":"), ensure_ascii=False)
    js = (
        "/* Generated by src/export_web.py - do not edit by hand.\n"
        f" * Banking77 intent model, {len(spec['classes'])} classes, {len(spec['vocab'])} features.\n"
        " * Loaded by index.html with a plain <script> tag: no fetch, no network at run time.\n"
        " */\n"
        "(function (root, spec) {\n"
        "  if (typeof module === 'object' && module.exports) { module.exports = spec; }\n"
        "  else { root.TRIAGE_MODEL = spec; }\n"
        "})(typeof globalThis !== 'undefined' ? globalThis : this, "
        + payload + ");\n"
    )
    (WEB / "model.js").write_text(js)
    print(f"web/model.js written: {(WEB / 'model.js').stat().st_size / 1e6:.2f} MB")
    print(json.dumps(export_metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
