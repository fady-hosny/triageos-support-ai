"""Measure the frozen model on the official test split.

Run:  python3 src/evaluate.py

The test split is read here and nowhere else. Everything this script prints or
writes is measured on those 3,080 rows; no number is copied from training output.

Writes
  artifacts/metrics.json          every number the README and the demo quote
  artifacts/test_predictions.csv  per-row predictions, for error analysis
  reports/figures/*.png           the figures used in the report
  reports/metrics.md              a readable summary
"""
from __future__ import annotations

import json
import platform
import warnings
from datetime import datetime, timezone

import joblib
import matplotlib
import mlflow
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, top_k_accuracy_score)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from config import ARTIFACTS, FIGURES, INTENT_TO_QUEUE, QUEUE_NAMES, REPORTS, ROOT  # noqa: E402
from preprocess import load_test, load_train  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlruns.db'}")
plt.rcParams.update({"figure.dpi": 140, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(ARTIFACTS / "models.joblib")
    vectorizer, model = bundle["vectorizer"], bundle["model"]
    gate = bundle["gate"]

    train_df, test_df = load_train(), load_test()
    Xte = vectorizer.transform(test_df["text"])
    proba = model.predict_proba(Xte)
    classes = model.classes_
    pred = classes[proba.argmax(axis=1)]
    conf = proba.max(axis=1)
    y_true = test_df["intent"].to_numpy()

    label_idx = {c: i for i, c in enumerate(classes)}
    y_true_idx = np.array([label_idx[v] for v in y_true])

    intent_metrics = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, pred, average="weighted")),
        "top3_accuracy": float(top_k_accuracy_score(y_true_idx, proba, k=3, labels=np.arange(len(classes)))),
        "top5_accuracy": float(top_k_accuracy_score(y_true_idx, proba, k=5, labels=np.arange(len(classes)))),
    }

    # ---- queue level: the decision a triage desk actually makes ------------
    true_q = np.array([INTENT_TO_QUEUE[v] for v in y_true])
    pred_q = np.array([INTENT_TO_QUEUE[v] for v in pred])
    per_queue = []
    for q in QUEUE_NAMES:
        m = true_q == q
        intents_here = [i for i, qq in INTENT_TO_QUEUE.items() if qq == q]
        per_queue.append({
            "queue": q,
            "support": int(m.sum()),
            "accuracy": float(accuracy_score(true_q[m], pred_q[m])),
            # macro-F1 over this queue's own intents only, so a queue with 12
            # intents is not punished for the 65 intents it does not contain
            "macro_f1": float(f1_score(y_true[m], pred[m], labels=intents_here, average="macro", zero_division=0)),
        })
    queue_metrics = {
        "accuracy": float(accuracy_score(true_q, pred_q)),
        "macro_f1": float(f1_score(true_q, pred_q, average="macro")),
        "per_queue": per_queue,
    }

    # ---- routing gate measured on the test split --------------------------
    routed = conf >= gate["threshold"]
    gate_test = {
        "threshold": gate["threshold"],
        "coverage": float(routed.mean()),
        "accuracy_when_routed": float(accuracy_score(y_true[routed], pred[routed])) if routed.any() else None,
        "review_share": float(1 - routed.mean()),
        "accuracy_on_review_rows": float(accuracy_score(y_true[~routed], pred[~routed])) if (~routed).any() else None,
        "oof_coverage": gate["oof_coverage"],
        "oof_accuracy": gate["oof_accuracy"],
    }

    # ---- where it fails ----------------------------------------------------
    report = classification_report(y_true, pred, output_dict=True, zero_division=0)
    per_intent = [{"intent": k, "support": int(v["support"]), "precision": v["precision"],
                   "recall": v["recall"], "f1": v["f1-score"]}
                  for k, v in report.items() if isinstance(v, dict) and "support" in v
                  and k not in ("macro avg", "weighted avg")]
    worst = sorted([p for p in per_intent if p["support"] >= 20], key=lambda r: r["f1"])[:10]

    cm = confusion_matrix(y_true, pred, labels=list(classes))
    off = [(classes[i], classes[j], int(cm[i, j])) for i in range(len(classes))
           for j in range(len(classes)) if i != j and cm[i, j] > 0]
    confusions = sorted(off, key=lambda t: -t[2])[:12]

    # ---- are the test rows really unseen? ----------------------------------
    dup_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 4), min_df=2, sublinear_tf=True)
    Xtr = dup_vec.fit_transform(train_df["text"])
    Xdup = dup_vec.transform(test_df["text"])
    best_sim = np.zeros(Xdup.shape[0], dtype=np.float32)
    for s in range(0, Xdup.shape[0], 250):
        block = Xdup[s:s + 250] @ Xtr.T
        best_sim[s:s + 250] = np.asarray(block.max(axis=1).todense()).ravel()
    near_dup = best_sim >= 0.90
    near_dup_metrics = {
        "rule": "cosine similarity of character 4-grams >= 0.90 against any training row",
        "test_rows_with_near_copy_in_train": int(near_dup.sum()),
        "share": float(near_dup.mean()),
        "accuracy_on_unseen_rows": float(accuracy_score(y_true[~near_dup], pred[~near_dup])),
        "n_unseen_rows": int((~near_dup).sum()),
        "accuracy_on_near_duplicate_rows": float(accuracy_score(y_true[near_dup], pred[near_dup])) if near_dup.any() else None,
    }

    # ---- confidence vs accuracy -------------------------------------------
    edges = np.linspace(0, 1, 11)
    deciles = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        deciles.append({"from": round(float(lo), 1), "to": round(float(hi), 1), "n": int(m.sum()),
                        "mean_confidence": float(conf[m].mean()),
                        "accuracy": float((pred[m] == y_true[m]).mean())})

    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "name": "Banking77",
            "train_rows": int(len(train_df)), "test_rows": int(len(test_df)),
            "intents": int(len(classes)), "queues": len(QUEUE_NAMES),
            "source": "https://huggingface.co/datasets/PolyAI/banking77",
            "license": "CC BY 4.0",
            "split_rule": "official Banking77 train/test splits; nothing re-split; the test split is never used for fitting or tuning",
        },
        "model": {
            "type": "TF-IDF (word 1-2 grams, min_df=2, sublinear tf, L2) + multinomial logistic regression",
            "C": bundle["meta"]["C"], "features": bundle["meta"]["n_features"],
            "training": "fitted on the official training split only",
            "threshold_rule": "confidence cut chosen from 5-fold out-of-fold predictions on the training split",
        },
        "intent": intent_metrics,
        "queue": queue_metrics,
        "gate": gate_test,
        "worst_intents": worst,
        "confusions": [{"true": a, "predicted": b, "count": c} for a, b, c in confusions],
        "near_duplicate": near_dup_metrics,
        "confidence_bins": deciles,
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__},
    }
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    pd.DataFrame({
        "text": test_df["text"], "true_intent": y_true, "predicted_intent": pred,
        "true_queue": true_q, "predicted_queue": pred_q, "confidence": conf,
        "correct": pred == y_true, "routed": routed,
    }).to_csv(ARTIFACTS / "test_predictions.csv", index=False)

    # ---- figures -----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    counts = train_df["intent"].value_counts().tail(20)
    ax.barh(counts.index, counts.values, color="#334155", height=0.7)
    ax.set_xlabel("training rows")
    ax.set_title("20 smallest-support intents (77 intents in total)")
    fig.tight_layout(); fig.savefig(FIGURES / "01_intent_support.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.hist(train_df["text"].str.split().str.len(), bins=40, color="#334155", label="train")
    ax.hist(test_df["text"].str.split().str.len(), bins=40, color="#94a3b8", alpha=0.7, label="test")
    ax.set_xlabel("words per message"); ax.set_ylabel("rows"); ax.legend()
    ax.set_title("Message length, train vs test")
    fig.tight_layout(); fig.savefig(FIGURES / "02_length_distribution.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    pq = sorted(per_queue, key=lambda r: r["macro_f1"])
    ax.barh([r["queue"] for r in pq], [r["macro_f1"] for r in pq], color="#334155", height=0.7)
    for i, r in enumerate(pq):
        ax.text(r["macro_f1"] + 0.005, i, f'{r["macro_f1"]:.3f} (n={r["support"]})', va="center", fontsize=8)
    ax.set_xlim(0, 1.12); ax.set_xlabel("macro-F1 within queue")
    ax.set_title("Queue routing on the test split")
    fig.tight_layout(); fig.savefig(FIGURES / "03_queue_macro_f1.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    labels = [f"{a} -> {b}" for a, b, _ in confusions[:10]][::-1]
    values = [c for _, _, c in confusions[:10]][::-1]
    ax.barh(labels, values, color="#64748b", height=0.7)
    ax.set_xlabel("test rows")
    ax.set_title("Most frequent intent confusions (true -> predicted)")
    fig.tight_layout(); fig.savefig(FIGURES / "04_confusions.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], "--", color="#94a3b8", linewidth=1)
    ax.plot([d["mean_confidence"] for d in deciles], [d["accuracy"] for d in deciles],
            marker="o", color="#334155")
    ax.set_xlabel("mean confidence in bin"); ax.set_ylabel("accuracy in bin")
    ax.set_title("Confidence vs accuracy (10 bins)")
    fig.tight_layout(); fig.savefig(FIGURES / "05_confidence.png"); plt.close(fig)

    write_markdown(metrics)
    print(json.dumps({k: metrics[k] for k in ("intent", "queue", "gate", "near_duplicate")}, indent=2))
    return 0


def write_markdown(m: dict) -> None:
    lines = [
        "# Measured results",
        "",
        f"Generated {m['generated_at']} by `src/evaluate.py` on the official Banking77 test split.",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Intent accuracy (77 classes) | {m['intent']['accuracy']:.4f} |",
        f"| Intent macro-F1 | {m['intent']['macro_f1']:.4f} |",
        f"| Intent top-3 accuracy | {m['intent']['top3_accuracy']:.4f} |",
        f"| Intent top-5 accuracy | {m['intent']['top5_accuracy']:.4f} |",
        f"| Queue accuracy (8 queues) | {m['queue']['accuracy']:.4f} |",
        f"| Queue macro-F1 | {m['queue']['macro_f1']:.4f} |",
        f"| Auto-routed share | {m['gate']['coverage']:.1%} |",
        f"| Accuracy on auto-routed rows | {m['gate']['accuracy_when_routed']:.4f} |",
        f"| Accuracy on rows sent to a human | {m['gate']['accuracy_on_review_rows']:.4f} |",
        f"| Test rows with a near-copy in train | {m['near_duplicate']['test_rows_with_near_copy_in_train']} / {m['dataset']['test_rows']} |",
        f"| Accuracy on rows without a near-copy | {m['near_duplicate']['accuracy_on_unseen_rows']:.4f} |",
        "",
        "## Worst intents (support >= 20)",
        "",
        "| Intent | Support | F1 |",
        "| --- | --- | --- |",
    ]
    for r in m["worst_intents"]:
        lines.append(f"| {r['intent']} | {r['support']} | {r['f1']:.3f} |")
    lines += ["", "## Most frequent confusions", "", "| True | Predicted | Rows |", "| --- | --- | --- |"]
    for c in m["confusions"]:
        lines.append(f"| {c['true']} | {c['predicted']} | {c['count']} |")
    lines += ["", "## Per queue", "", "| Queue | Support | Accuracy | Macro-F1 |", "| --- | --- | --- | --- |"]
    for r in m["queue"]["per_queue"]:
        lines.append(f"| {r['queue']} | {r['support']} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} |")
    lines += ["", "## Confidence bins", "", "| Confidence | Rows | Mean confidence | Accuracy |", "| --- | --- | --- | --- |"]
    for d in m["confidence_bins"]:
        lines.append(f"| {d['from']:.1f}-{d['to']:.1f} | {d['n']} | {d['mean_confidence']:.3f} | {d['accuracy']:.3f} |")

    comp_path = ARTIFACTS / "model_comparison.json"
    if comp_path.exists():
        comp = json.loads(comp_path.read_text())
        lines += ["", "## Model comparison", "",
                  f"Three families, same features, same split. Evaluated on {comp['evaluated_on']}. "
                  f"Tuning: {comp['tuning']}.",
                  "", "| Model | Accuracy | Macro-F1 | Fit time | Probabilities |", "| --- | --- | --- | --- | --- |"]
        for r in comp["models"]:
            lines.append(f"| {r['model']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | "
                         f"{r['fit_seconds']}s | {'yes' if r['has_probabilities'] else 'no'} |")
        lines += ["", f"**Shipped: {comp['shipped']}.** {comp['why_shipped']}"]
    (REPORTS / "metrics.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    mlflow.set_experiment("ticket-triage")
    with mlflow.start_run(run_name="evaluate-banking77-test"):
        rc = main()
        m = json.loads((ARTIFACTS / "metrics.json").read_text())
        mlflow.log_metrics({"test_accuracy": m["intent"]["accuracy"],
                            "test_macro_f1": m["intent"]["macro_f1"],
                            "test_top3_accuracy": m["intent"]["top3_accuracy"],
                            "test_queue_accuracy": m["queue"]["accuracy"],
                            "test_routed_share": m["gate"]["coverage"],
                            "test_accuracy_routed": m["gate"]["accuracy_when_routed"]})
        mlflow.log_artifact(str(ARTIFACTS / "metrics.json"))
        mlflow.log_artifacts(str(FIGURES))
    raise SystemExit(rc)
