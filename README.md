# Support ticket triage — DEPI/ITI project

A text classifier that reads a customer support message and decides which team should
handle it, with a confidence cut that sends uncertain cases to a human. The trained
weights run in the browser, so the demo needs no server and no network.

Everything here is measured on a held-out test split that was never used for training
or tuning. Every number in the app is read from a file this pipeline produced.

---

## 1. Results

Measured by `src/evaluate.py` on the official Banking77 test split (3,080 messages),
generated 2026-12-08. Full tables in `reports/metrics.md`.

| Metric | Value |
| --- | --- |
| Intent accuracy (77 classes) | **0.8880** (2,735 / 3,080) |
| Intent macro-F1 | 0.8885 |
| Intent top-3 accuracy | 0.9675 |
| Intent top-5 accuracy | 0.9854 |
| Queue accuracy (8 queues) | **0.9536** |
| Queue macro-F1 | 0.9521 |
| Messages auto-routed | 83.4% at 0.9482 accuracy |
| Messages sent to a human | 16.6%, of which 0.5859 would have been right |
| 5-fold cross-validation on the training split | 0.8761 accuracy / 0.8748 macro-F1 |
| Test rows with a near-copy in the training split | 446 / 3,080 (14.5%) |
| Accuracy on the 2,634 rows without a near-copy | 0.8736 |

### Model comparison

The brief asks for more than one model. Three families, same features, same split
(`reports/model-comparison.md`, repeated in `reports/metrics.md`):

| Model | Accuracy | Macro-F1 | Fit time | Probabilities |
| --- | --- | --- | --- | --- |
| Multinomial Naive Bayes | 0.7990 | 0.7857 | 0.0 s | yes |
| LinearSVC | 0.8906 | 0.8906 | 0.5 s | no |
| Logistic regression (shipped) | 0.8880 | 0.8885 | 5.9 s | yes |

LinearSVC is 0.0021 macro-F1 ahead. It does not return a probability per class, so it
cannot drive the confidence cut, and it does not export as a weight table the browser can
multiply. Logistic regression gives up 0.2 points for both, which is why it ships.

The last two rows of the table above are the honest correction. The dataset contains near-duplicate
messages, so part of the headline score comes from near-copies of training rows. When
those are removed the model still gets 87.4%, which is the number to quote if someone
challenges the result.

## 2. Dataset

**Banking77** (PolyAI, CC BY 4.0) — https://huggingface.co/datasets/PolyAI/banking77

- 10,003 training messages and 3,080 test messages, real customer support queries to a
  retail bank, each labelled with one of 77 fine-grained intents (e.g. `card_arrival`,
  `transaction_charged_twice`, `exchange_rate`).
- The official train/test split is used as published. Nothing is re-split, and the test
  split is not read by `train.py` at all.
- The 77 intents are assigned to 8 support queues by a hand-written mapping in
  `src/config.py`. That mapping is a product decision, not a learned artefact; it is
  checked at import time so no intent can be left unassigned.
- Files are downloaded with checksums pinned in `src/fetch_data.py`, so the exact bytes
  behind every number can be re-fetched.

### Exploratory analysis

`reports/eda.md` covers the exploratory part of the brief, all of it computed from the
data rather than described: rows and duplicates, label distribution per intent and per
queue, message length in train versus test, vocabulary size and the most common tokens,
the near-duplicate finding, and the highest-weight terms per queue read off the fitted
model. Two figures show the distributions: `reports/figures/01_intent_support.png`
(the 20 thinnest intents) and `reports/figures/02_length_distribution.png`.

Why not a "support ticket" dataset with subject/body/priority columns: the public ones
we tested do not carry a learnable label. The 20k multilingual ticket set on Hugging
Face assigns its `queue` label at random with respect to the text (a linear model scores
48% on 10 classes, close to the 29% majority baseline), and the common Kaggle mirror of
the 8,469-row ticket dataset has its text column shuffled (19% on 5 classes, chance
level). Training on either would have produced a model that looks trained and predicts
nothing, which is exactly the failure this rebuild is meant to remove.

## 3. Pipeline

```
fetch_data.py   download + checksum the dataset
     |
preprocess.py   NFKC, Arabic-script normalisation, lowercase, whitespace collapse
     |
train.py        TF-IDF (word 1-2 grams) -> logistic regression
     |          gate threshold from 5-fold out-of-fold predictions
     |
compare_models.py  Naive Bayes / LinearSVC / logistic regression on the same split
     |
evaluate.py     official test split: accuracy, macro-F1, top-k, per-queue,
     |          confusions, near-duplicate analysis, figures
     |
eda.py          reports/eda.md: distribution, length, vocabulary, top terms per queue
     |
export_web.py   prune + int16-quantise weights -> web/model.js (2.35 MB)
     |
verify_export.py browser inference vs Python inference on 300 test rows
```

Commands (or `make all` for the whole chain):

```bash
make data      # ~2 s, downloads 0.8 MB, verifies checksums
make train     # ~40 s, writes artifacts/models.joblib
make compare   # ~11 s, three model families on the same split
make eval      # ~10 s, writes artifacts/metrics.json + reports/
make eda       # ~1 s, writes reports/eda.md
make export    # ~2 s, writes web/model.js
make verify    # ~2 s, parity + accuracy check
make republish # re-writes web/model.js so the page can show the parity result
               # (`make all` runs the chain in this order)
make test      # pytest, 5 tests, < 1 s
make serve     # http://localhost:8000 (optional; the page also opens from disk)
```

Python 3.10 with the versions pinned in `requirements.txt`
(scikit-learn 1.7.2, numpy 2.2.6, pandas 2.3.3, duckdb 1.5.6, mlflow 3.18.0).
MLflow runs are written to `mlruns.db`; `make mlflow-ui` opens them.

## 4. Model

One multinomial logistic regression over TF-IDF features.

- Features: word unigrams and bigrams, `min_df=2`, sublinear term frequency, L2 norm,
  10,292 features. The vocabulary is fitted on the training split only.
- Regularisation: C = 4.0, chosen once and left fixed.
- Why this and not a transformer: the weights are readable, so any prediction can be
  explained by the words that produced it, and the whole model exports to 2.35 MB that a
  browser multiplies without a server. A fine-tuned Arabic or English transformer would
  score higher (published Banking77 baselines are in the low 90s) and would need a
  backend or a much larger download. That trade-off is deliberate, and it is the first
  thing to revisit with more time.

The app shows the explanation it computes from those weights: for the chosen intent, the
top features ranked by `weight × tf-idf`.

### The human-review gate

A single confidence threshold, 33.6%, set on out-of-fold predictions so it is never
fitted on the rows it is measured on. Messages below it are not auto-routed.

On the training split (5-fold out-of-fold) it routes 76.0% of messages at 95.0% accuracy.
On the test split it routes 83.4% at 94.8%. The 16.6% it holds back are the messages the
model is least sure about, and on those it is right only 58.6% of the time. That is the
practical claim of the project: most traffic goes straight to the right team, and the
rest goes to a person instead of being guessed at.

## 5. The demo

`web/index.html` — open it directly from disk. No server, no CDN, no network call at run
time: the model, the taxonomy, the policy and the measured metrics all live in
`web/model.js`, which `src/export_web.py` generates.

The page shows, for one message:

1. the queue, the intent and the confidence, and whether it auto-routes or goes to a human;
2. the top five intents with probabilities;
3. the evidence: which features pushed the chosen intent up;
4. a reply skeleton assembled from the routing policy in `src/policy.py`, each line
   labelled with the policy field it came from;
5. the measured performance of the model that is running, read from the same file.

The reply is a template filled from a written policy. It is not generated text, and the
interface says so.

### Parity

`src/verify_export.py` runs the browser inference (`web/triage.js`) and the Python
re-implementation of the same spec (`src/js_model.py`) over 300 test messages and
compares them:

- intent mismatches: 0 / 300
- largest probability difference: 1.1e-16
- exported file accuracy on the full test split: 0.8880, identical to scikit-learn

This is what makes the numbers on the page trustworthy: the model in the browser is the
model that was measured, not a re-implementation that drifted.

## 6. Layout

```
src/config.py          paths, seed, labels, taxonomy, feature settings
src/fetch_data.py      downloads + checksum verification
src/preprocess.py      cleaning (mirrored in web/triage.js)
src/features.py        the TF-IDF definition
src/train.py           fit + out-of-fold gate
src/compare_models.py  Naive Bayes / LinearSVC / logistic regression comparison
src/eda.py             exploratory tables -> reports/eda.md
src/evaluate.py        test metrics, figures, reports/metrics.md
src/policy.py          the routing policy the reply template uses
src/export_web.py      weights -> web/model.js
src/js_model.py        Python mirror of the browser inference
src/verify_export.py   parity + exported accuracy
web/                   index.html, app.js, triage.js, styles.css, model.js
tests/                 pytest suite + the node parity harness
artifacts/             models.joblib, metrics.json, parity.json, predictions
reports/               metrics.md, model-comparison.md, eda.md, figures
```

## 7. Limitations

- **English only.** The model is trained on English messages. Arabic input is normalised
  and then classified anyway, and the page warns that the result is not meaningful. See
  section 8.
- **No priority label.** Banking77 labels intent, not urgency. The earlier build showed a
  priority field; there is no data behind it here, so it is not shown. A real priority
  model needs tickets with an SLA or escalation label attached.
- **Fixed intent set.** The 77 intents are closed. A message about something outside them
  is still forced into the nearest intent, which is why the confidence gate matters.
- **Short messages.** Median length is 10 words. Long, multi-issue tickets would need
  segmentation first; the model would pick whichever intent dominates the text.
- **Near-duplicates.** 14.5% of test rows resemble a training row closely. The 87.4%
  figure is the one measured without them.
- **Confidence is not calibrated.** The bins in `reports/metrics.md` show the model is
  under-confident at the top end. The gate only needs the ordering to be right, which it
  is, but a temperature fit on the validation data would make the displayed percentages
  more literal.
- **Queue mapping is hand-written.** If the business reorganises its teams, `config.py`
  changes and nothing else does.

## 8. Arabic input

The question comes up because this is an Egyptian program, so the answer is explicit.

- The model is trained on English. It cannot classify Arabic, and the page says so when
  the input is mostly Arabic script.
- There is no public Arabic support-ticket dataset large enough to train on. The one we
  found and downloaded (`sultanAtawi/arabic-support-labels`, 1,000 rows) contains 25
  unique sentences repeated about 40 times each; five-fold cross-validation on it is
  meaningless, and it is not used here.
- The path that would work: take the same pipeline, replace the dataset with 3,000–5,000
  labelled Arabic tickets from a real desk (or a machine-translated copy of Banking77,
  which must then be labelled as translated everywhere it is reported), and keep the
  evaluation protocol identical. The code does not change; only `fetch_data.py`,
  `preprocess.py` (Arabic normalisation is already there) and the label list do.

## 9. What changed from the earlier TriageOS build

Kept: the routing idea, the policy-driven reply, the browser-only delivery.

Removed or replaced, because it was not real:

- a "semantic engine" made of hand-written cue phrases presented as a model;
- a 92.03% LinearSVC and 90.78% XLM-R figure for a backend that did not exist;
- CLIP and RAG named in the interface with neither implemented;
- a fixed reply string presented as generated text;
- substring matching that misrouted messages (an amount containing "500" sent to a P0
  queue; "تسليم" matching inside "سليم").

What replaced them: a trained model with a published, reproducible score; a browser
build verified to produce the same predictions as Python; a reply assembled from a
policy file with each line attributed; and one measured confidence cut instead of rules.

## 10. Credits

- Banking77: Casanueva et al., *Efficient Intent Detection with Dual Sentence Encoders*,
  2020. Dataset released by PolyAI under CC BY 4.0.
- Label-name mapping file: the `mteb/banking77` mirror on Hugging Face.
- The dataset is used for coursework; the CC BY-NC and research terms of the original
  release apply to any redistribution.
