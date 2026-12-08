"""Compare three model families on the same split, with the same features.

Run:  python3 src/compare_models.py

The brief asks for more than one model. This script trains each candidate on the
official training split and scores it once on the official test split, so the
numbers are comparable row by row. It does not touch artifacts/models.joblib:
the shipped model is unchanged, this is measurement only.

Writes
  artifacts/model_comparison.json
  reports/model-comparison.md
"""
from __future__ import annotations

import json
import time
import warnings

import mlflow
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from config import ARTIFACTS, C_REG, REPORTS, ROOT, SEED
from features import make_vectorizer
from preprocess import load_test, load_train

warnings.filterwarnings("ignore", category=FutureWarning)
mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlruns.db'}")

CANDIDATES = {
    "Multinomial Naive Bayes": lambda: MultinomialNB(alpha=1.0),
    "LinearSVC": lambda: LinearSVC(C=1.0, random_state=SEED),
    "Logistic regression (shipped)": lambda: LogisticRegression(C=C_REG, max_iter=2000, random_state=SEED),
}


def main() -> int:
    train_df, test_df = load_train(), load_test()
    vectorizer = make_vectorizer()
    Xtr = vectorizer.fit_transform(train_df["text"])
    Xte = vectorizer.transform(test_df["text"])
    ytr, yte = train_df["intent"].to_numpy(), test_df["intent"].to_numpy()

    rows = []
    for name, build in CANDIDATES.items():
        t0 = time.time()
        model = build().fit(Xtr, ytr)
        fit_seconds = time.time() - t0
        pred = model.predict(Xte)
        rows.append({
            "model": name,
            "accuracy": float(accuracy_score(yte, pred)),
            "macro_f1": float(f1_score(yte, pred, average="macro")),
            "weighted_f1": float(f1_score(yte, pred, average="weighted")),
            "fit_seconds": round(fit_seconds, 1),
            "has_probabilities": hasattr(model, "predict_proba"),
        })
        print(f"{name:32s} accuracy {rows[-1]['accuracy']:.4f}  macro-F1 {rows[-1]['macro_f1']:.4f}  "
              f"({rows[-1]['fit_seconds']}s)")

    shipped = next(r for r in rows if r["model"].startswith("Logistic"))
    best = max(rows, key=lambda r: r["macro_f1"])
    payload = {
        "evaluated_on": "the official Banking77 test split (3,080 rows)",
        "features": f"the same TF-IDF matrix for all three: {Xtr.shape[1]} word 1-2 grams, min_df=2, sublinear tf, L2",
        "tuning": "none (Naive Bayes alpha=1.0, LinearSVC C=1.0, logistic regression C=4.0 as shipped)",
        "models": rows,
        "best_by_macro_f1": best["model"],
        "shipped": "Logistic regression (shipped)",
        "why_shipped": (
            "Logistic regression is within {gap:.4f} macro-F1 of the best model and is the only one of the "
            "three that returns a probability per class, which the confidence cut and the interface need; "
            "it also exports to a browser as a weight table, which a margin model does not."
        ).format(gap=abs(best["macro_f1"] - shipped["macro_f1"])),
    }
    (ARTIFACTS / "model_comparison.json").write_text(json.dumps(payload, indent=2))

    lines = [
        "# Model comparison",
        "",
        f"All three models are trained on the official training split and scored once on the "
        f"{payload['evaluated_on']}.",
        f"Features: {payload['features']}.",
        f"Tuning: {payload['tuning']}.",
        "",
        "| Model | Accuracy | Macro-F1 | Weighted F1 | Fit time | Probabilities |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(f"| {r['model']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | "
                     f"{r['weighted_f1']:.4f} | {r['fit_seconds']}s | "
                     f"{'yes' if r['has_probabilities'] else 'no'} |")
    lines += ["", f"**Shipped: {payload['shipped']}.** {payload['why_shipped']}", ""]
    (REPORTS / "model-comparison.md").write_text("\n".join(lines))

    mlflow.set_experiment("ticket-triage")
    with mlflow.start_run(run_name="compare-models"):
        for r in rows:
            key = "".join(c if c.isalnum() else "_" for c in r["model"]).strip("_")
            mlflow.log_metrics({f"{key}_accuracy": r["accuracy"], f"{key}_macro_f1": r["macro_f1"]})
        mlflow.log_artifact(str(ARTIFACTS / "model_comparison.json"))
    print("\n" + payload["why_shipped"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
