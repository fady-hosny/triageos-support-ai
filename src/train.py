"""Fit the classifier and freeze everything the demo needs.

Run:  python3 src/train.py

Writes
  artifacts/models.joblib   vectoriser, logistic-regression head, routing gate, metadata
  mlruns.db                 MLflow run: parameters, cross-validated metrics, artefacts

Rules
  * trained on the official Banking77 training split only; the test split is not
    read here at all
  * the confidence cut for "send to a human" is set from out-of-fold predictions,
    so it is never fitted on the rows it is later measured on
  * one model, one feature space, linear weights: every prediction can be
    explained by the words that produced it
"""
from __future__ import annotations

import json
import platform
import time
import warnings

import joblib
import mlflow
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from config import ARTIFACTS, C_REG, GATE_PRECISION, N_FOLDS, ROOT, SEED
from features import make_vectorizer
from preprocess import load_train

warnings.filterwarnings("ignore", category=FutureWarning)
mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlruns.db'}")


def routing_gate(probs: np.ndarray, y: np.ndarray, target: float = GATE_PRECISION):
    """Smallest confidence cut that reaches `target` accuracy on out-of-fold data.

    Returns (threshold, coverage, accuracy among routed rows).
    """
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    order = np.argsort(-conf)
    conf_s, correct_s = conf[order], correct[order]
    acc = np.cumsum(correct_s) / np.arange(1, len(conf_s) + 1)
    ok = np.where(acc >= target)[0]
    if len(ok) == 0:
        return 1.01, 0.0, float("nan")
    k = ok[-1]
    return float(conf_s[k]), float((k + 1) / len(conf_s)), float(acc[k])


def main() -> int:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    df = load_train()
    print(f"train rows: {len(df)}  intents: {df['intent'].nunique()}  queues: {df['queue'].nunique()}")

    vectorizer = make_vectorizer()
    t0 = time.time()
    X = vectorizer.fit_transform(df["text"])
    y = df["intent"].to_numpy()
    print(f"features: {X.shape[1]} (vocabulary fitted on training rows only, {time.time()-t0:.1f}s)")

    clf = LogisticRegression(C=C_REG, max_iter=2000, random_state=SEED)
    clf.fit(X, y)
    print(f"model fitted in {time.time()-t0:.1f}s")

    # ---- out-of-fold predictions: the honest estimate + the gate threshold --
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof = cross_val_predict(
        LogisticRegression(C=C_REG, max_iter=2000, random_state=SEED),
        X, y, cv=cv, method="predict_proba", n_jobs=1,
    )
    classes = clf.classes_
    y_idx = np.searchsorted(classes, y)
    oof_acc = float(accuracy_score(y, classes[oof.argmax(axis=1)]))
    oof_f1 = float(f1_score(y, classes[oof.argmax(axis=1)], average="macro"))
    gate_t, coverage, gate_acc = routing_gate(oof, y_idx)
    print(f"{N_FOLDS}-fold out-of-fold: accuracy {oof_acc:.4f}  macro-F1 {oof_f1:.4f}")
    print(f"gate at confidence >= {gate_t:.3f}: auto-routes {coverage:.1%} "
          f"at {gate_acc:.3f} accuracy; the rest goes to a human")

    joblib.dump({
        "vectorizer": vectorizer,
        "model": clf,
        "gate": {"threshold": gate_t, "oof_coverage": coverage, "oof_accuracy": gate_acc,
                 "target_precision": GATE_PRECISION},
        "oof": {"accuracy": oof_acc, "macro_f1": oof_f1, "folds": N_FOLDS},
        "meta": {"seed": SEED, "C": C_REG, "sklearn": sklearn.__version__,
                 "python": platform.python_version(), "n_train": int(len(df)),
                 "n_features": int(X.shape[1]), "n_intents": int(len(classes))},
    }, ARTIFACTS / "models.joblib")

    (ARTIFACTS / "train_report.json").write_text(json.dumps({
        "train_rows": int(len(df)), "n_features": int(X.shape[1]), "n_intents": int(len(classes)),
        "oof_accuracy": oof_acc, "oof_macro_f1": oof_f1,
        "gate": {"threshold": gate_t, "coverage": coverage, "accuracy": gate_acc},
    }, indent=2))
    print("wrote artifacts/models.joblib")
    return 0


if __name__ == "__main__":
    mlflow.set_experiment("ticket-triage")
    with mlflow.start_run(run_name="train-banking77-tfidf-logreg"):
        rc = main()
        rep = json.loads((ARTIFACTS / "train_report.json").read_text())
        mlflow.log_params({"model": "logreg", "C": C_REG, "ngram_range": "1-2",
                           "min_df": 2, "max_features": 30000, "sublinear_tf": True,
                           "seed": SEED})
        mlflow.log_metrics({"oof_accuracy": rep["oof_accuracy"],
                            "oof_macro_f1": rep["oof_macro_f1"],
                            "gate_threshold": rep["gate"]["threshold"],
                            "gate_coverage": rep["gate"]["coverage"]})
        mlflow.log_artifact(str(ARTIFACTS / "train_report.json"))
        mlflow.log_artifact(str(ARTIFACTS / "models.joblib"))
    raise SystemExit(rc)
