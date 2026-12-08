# Discussion guide

For the graded discussion of the DEPI/ITI support ticket classifier.
Read the numbers table once, run the demo twice, then skim the answers.

---

## 1. The demo, in order (3 minutes)

1. Open `web/index.html`. Say: "this page has no server; the model file is in the
   repository and runs in the browser."
2. Point at the header: intent accuracy 0.8880, queue accuracy 0.9536, held-out n=3080.
   Say: "these come from a file the training pipeline wrote, not from the page."
3. Type a ticket, for example: "I paid with my card at a restaurant yesterday and the
   same amount shows twice on my statement". Press Classify.
   - Queue: Card payments & disputes. Intent: transaction_charged_twice. Confidence 79.6%.
   - Auto-route, because 79.6% is above the 33.6% cut.
4. Open the Evidence panel: the words that pushed this intent are "twice", "same",
   "restaurant". Say: "each number is weight × tf-idf for that intent."
5. Type something vague, for example "hello, I have a question about my account".
   - Confidence falls below the cut, the badge turns to human review.
   - Say: "16.6% of held-out messages land here; on those the model is right only 58.6%,
     so a person decides instead of the model guessing."
6. Open the Reply template panel: the reply is assembled from the routing policy, and
   every line names the policy field it came from. Say: "this is a template, not
   generated text, and we label it that way."
7. Open Per-queue accuracy and scroll to Measured performance: the full table, including
   the near-duplicate correction.

If someone asks for proof the browser is running the same model that was scored:
run `make verify`. It prints 0 intent mismatches over 300 test messages and an exported
accuracy identical to scikit-learn's.

## 2. Numbers to memorise

| Question | Answer |
| --- | --- |
| Intent accuracy, 77 classes | 0.8880 |
| Queue accuracy, 8 queues | 0.9536 |
| Top-3 accuracy | 0.9675 |
| Cross-validation on training data | 0.8761 |
| Auto-routed share / accuracy | 83.4% / 0.9482 |
| Held back for a human / accuracy there | 16.6% / 0.5859 |
| Accuracy without near-duplicate test rows | 0.8736 |
| Training rows / test rows | 10,003 / 3,080 |
| Features | 10,292 word 1-2 grams |
| Auto-route cut | 33.6% confidence |

## 3. Questions and answers

**Why this dataset?**
Banking77: 10,003 real customer messages to a bank, 77 intents, official train/test
split, CC BY 4.0. We tried the popular "support ticket" datasets first and measured
them: one assigns its queue label at random against the text (48% on 10 classes, 29%
majority baseline), another has its text column shuffled (19% on 5 classes, chance). A
model trained on those scores well and predicts nothing.

**Why logistic regression and not BERT?**
Three reasons. The weights are readable, so we can show why a ticket went to a queue.
The whole model is 2.35 MB and runs in the browser with no server. It trains in 40
seconds, so the whole pipeline is reproducible in front of you. A fine-tuned transformer
would score a few points higher and needs a backend. We chose the version we can defend
line by line.

We also measured the alternatives on the same split: Multinomial Naive Bayes 0.7990
accuracy / 0.7857 macro-F1, LinearSVC 0.8906 / 0.8906, logistic regression 0.8880 /
0.8885. LinearSVC is 0.21 points ahead on macro-F1 and returns no probabilities, so it
cannot drive the confidence cut, and it cannot be exported as a browser weight table.
That is the whole reason logistic regression ships.

**88.8% — is that good?**
Published Banking77 baselines with sentence encoders are in the low 90s, so this is in
the expected range for a linear model. More useful: 95.4% at the queue level, which is
the decision the business makes, and 96.8% for the true intent appearing in the top 3.

**How do you know the model is not just memorising?**
We checked. 14.5% of the test rows are near-copies of a training row (character 4-gram
cosine ≥ 0.90). Remove them and accuracy is 87.4% on the remaining 2,634 rows. We also
report 5-fold cross-validation on the training split, 87.6%, which is close to the test
number, so there is no split-specific luck.

**Why 77 intents and 8 queues?**
The dataset labels 77 intents. A support desk has teams, not 77 queues, so `config.py`
maps each intent to one of 8 queues. The mapping is written by hand and checked at
import; it is a product decision, not something the model learned.

**Where is priority?**
Not in this build. Banking77 has no urgency label, and a priority field with no data
behind it is exactly what we removed from the earlier version. A real priority model
needs tickets with an SLA or escalation label.

**What happens with Arabic input?**
The model is English only. When the input is mostly Arabic script the page says so and
warns that the routing is not meaningful. There is no public Arabic support-ticket
dataset big enough to train on: the one we downloaded has 25 unique sentences repeated
about 40 times. To add Arabic properly you keep the pipeline, replace the data with
3,000–5,000 labelled Arabic tickets, and keep the same evaluation protocol.

**How is the confidence cut chosen?**
From 5-fold out-of-fold predictions on the training split: the smallest confidence at
which the model is right 95% of the time. It never sees the test rows. On test it routes
83.4% at 94.8%.

**What is the reply? Is it generated?**
No. It is a template filled from a policy file: owner team, first-response hours,
required information, escalation condition. Each line in the interface names the policy
field it came from. Calling it generated text would be false, so we do not.

**What does the model do badly?**
The worst intents are balance and pending-status questions (`balance_not_updated_after_bank_transfer`,
`pending_transfer`, `card_not_working`, around 0.71–0.78 F1), because "not arrived yet" and
"not updated" are phrased the same way across several intents. The confusion table in
`reports/metrics.md` lists them.

**What would break in production?**
Anything outside the 77 intents, long multi-issue tickets, non-English text, and
tickets that depend on account data the model cannot see. The confidence gate limits the
damage but does not remove it.

**How would you know it is still working next month?**
Log the routed queue, the confidence and the agent's correction. The share of corrected
routings is the metric to watch; when it rises, retrain on the corrected examples. The
gate threshold is a parameter of that monitoring, not a one-off decision.

**What did you remove from the earlier version?**
A cue-phrase matcher presented as a semantic engine, two accuracy figures for a backend
that did not exist, CLIP and RAG named in the interface but not implemented, a fixed
reply string, and substring matching that sent any amount containing "500" to an
escalation queue. All of it replaced by one trained model with measured numbers.

**What would you do with another week?**
Three things in order: temperature scaling so the displayed confidence is literal, a
multi-issue splitter for long tickets, and 3,000 labelled Arabic tickets so the model
covers the customers this program actually serves.

**How do we know the numbers on the page are not typed in?**
They are read at load time from `web/model.js`, which `src/export_web.py` writes from
`artifacts/metrics.json`, which `src/evaluate.py` writes from the test split. Change the
model, re-run the pipeline, and the page changes with it. `make verify` checks that the
exported file still scores what the metrics claim.

## 4. What not to claim

- Do not say it is trained on the team's own tickets. It is trained on Banking77.
- Do not say it handles Arabic.
- Do not call the reply AI-generated or say it uses a language model.
- Do not quote 88.8% without the queue number or the near-duplicate correction if the
  discussion turns to how honest the evaluation is.
- Do not say it is deployed. It runs from a file in the repository.
