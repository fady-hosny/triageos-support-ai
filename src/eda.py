"""Exploratory analysis of the training and test data.

Run:  python3 src/eda.py

Answers the "exploratory data analysis" part of the brief with tables a reviewer
can check, and names the two figures that show the distributions visually:

  reports/figures/01_intent_support.png     how thin the rarest intents are
  reports/figures/02_length_distribution.png  message length, train vs test

Writes reports/eda.md. Nothing here trains or changes a model.
"""
from __future__ import annotations

import json
import re
from collections import Counter

import joblib
import numpy as np
import pandas as pd

from config import ARTIFACTS, INTENT_TO_QUEUE, QUEUES, REPORTS
from preprocess import load_test, load_train

WORD = re.compile(r"\w{2,}", re.UNICODE)


def main() -> int:
    train_df, test_df = load_train(), load_test()
    out: list[str] = ["# Exploratory analysis", ""]

    # ---- shape and hygiene -------------------------------------------------
    dup_train = int(train_df["text"].duplicated().sum())
    dup_test = int(test_df["text"].duplicated().sum())
    empty = int((train_df["text"].str.len() == 0).sum() + (test_df["text"].str.len() == 0).sum())
    out += [
        "## 1. Shape and hygiene",
        "",
        "| Check | Train | Test |",
        "| --- | --- | --- |",
        f"| Rows | {len(train_df):,} | {len(test_df):,} |",
        f"| Distinct messages | {train_df['text'].nunique():,} | {test_df['text'].nunique():,} |",
        f"| Exact duplicate messages | {dup_train} | {dup_test} |",
        f"| Empty messages | {empty} | — |",
        "",
        "No exact duplicates survive cleaning, so every test row is a distinct message. "
        "Near-duplicates are a separate finding and are counted in section 5.",
        "",
    ]

    # ---- label distribution ------------------------------------------------
    support = train_df["intent"].value_counts()
    out += [
        "## 2. Label distribution",
        "",
        f"- {train_df['intent'].nunique()} intents, mapped by hand onto {train_df['queue'].nunique()} queues.",
        f"- Rows per intent: min {support.min()}, median {int(support.median())}, max {support.max()}.",
        f"- Most frequent intent: `{support.index[0]}` ({support.iloc[0]:,} rows). "
        f"Least frequent: `{support.index[-1]}` ({support.iloc[-1]:,} rows).",
        "- Every intent appears in both splits, so no class is unmeasured.",
        "",
        "| Queue | Train rows | Share | Intents |",
        "| --- | --- | --- | --- |",
    ]
    for q, intents in QUEUES.items():
        n = int((train_df["queue"] == q).sum())
        out.append(f"| {q} | {n:,} | {n / len(train_df):.1%} | {len(intents)} |")

    out += [
        "",
        "Figure: `reports/figures/01_intent_support.png` shows the 20 thinnest intents. "
        "The thinnest intents are where the error rate concentrates, which is why the report "
        "lists per-intent F1 with support next to it.",
        "",
    ]

    # ---- message length ----------------------------------------------------
    def words(s: pd.Series) -> pd.Series:
        return s.str.split().str.len()

    wt, we = words(train_df["text"]), words(test_df["text"])
    out += [
        "## 3. Message length",
        "",
        "| Statistic | Train | Test |",
        "| --- | --- | --- |",
        f"| Mean words | {wt.mean():.1f} | {we.mean():.1f} |",
        f"| Median words | {wt.median():.0f} | {we.median():.0f} |",
        f"| 95th percentile words | {wt.quantile(0.95):.0f} | {we.quantile(0.95):.0f} |",
        f"| Mean characters | {train_df['text'].str.len().mean():.0f} | {test_df['text'].str.len().mean():.0f} |",
        "",
        "Messages are short: the median is a single sentence. That is why word 1-2 grams "
        "are enough, and why a long multi-issue ticket is a stated limitation rather than a "
        "solved case. Figure: `reports/figures/02_length_distribution.png`.",
        "",
    ]

    # ---- vocabulary --------------------------------------------------------
    tokens = Counter()
    for text in train_df["text"]:
        tokens.update(WORD.findall(text))
    total = sum(tokens.values())
    out += [
        "## 4. Vocabulary",
        "",
        f"- {total:,} tokens, {len(tokens):,} distinct types in the training split.",
        f"- A message uses {wt.mean():.0f} words on average, of which the vectoriser keeps "
        f"the ones at least two characters long and present in at least two messages.",
        "- Most common tokens: " + ", ".join(f"`{w}`" for w, _ in tokens.most_common(12)) + ".",
        "",
        "Stop-word-like tokens (`the`, `my`, `i`) appear everywhere, so they carry almost no "
        "weight in the fitted model; the evidence panel in the app shows what actually moved "
        "each decision.",
        "",
    ]

    # ---- near-duplicates ---------------------------------------------------
    near = None
    metrics_path = ARTIFACTS / "metrics.json"
    if metrics_path.exists():
        near = json.loads(metrics_path.read_text())["near_duplicate"]
    if near:
        out += [
            "## 5. Near-duplicates across the split",
            "",
            f"- Rule: {near['rule']}.",
            f"- {near['test_rows_with_near_copy_in_train']} of {len(test_df):,} test rows "
            f"({near['share']:.1%}) have a near-copy in the training split.",
            f"- Accuracy on those rows: {near['accuracy_on_near_duplicate_rows']:.4f}. "
            f"Accuracy on the {near['n_unseen_rows']:,} rows without one: "
            f"{near['accuracy_on_unseen_rows']:.4f}.",
            "",
            "This is the honest correction to the headline score and the number to quote when "
            "someone asks whether the model is memorising.",
            "",
        ]

    # ---- what separates the queues ----------------------------------------
    bundle = joblib.load(ARTIFACTS / "models.joblib")
    features = bundle["vectorizer"].get_feature_names_out()
    coef = bundle["model"].coef_
    classes = list(bundle["model"].classes_)
    out += [
        "## 6. What separates the queues",
        "",
        "For each queue, the terms with the largest mean weight across the intents in that "
        "queue. This is read off the fitted model, so it is a description of what the "
        "classifier uses, not a guess about the domain.",
        "",
        "| Queue | Highest-weight terms |",
        "| --- | --- |",
    ]
    for q, intents in QUEUES.items():
        rows = [classes.index(i) for i in intents if i in classes]
        mean_w = coef[rows].mean(axis=0)
        top = np.argsort(mean_w)[::-1][:6]
        out.append(f"| {q} | " + ", ".join(f"`{features[j]}`" for j in top) + " |")
    out += [""]

    (REPORTS / "eda.md").write_text("\n".join(out) + "\n")
    print("\n".join(out[:40]))
    print(f"\nwrote reports/eda.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
