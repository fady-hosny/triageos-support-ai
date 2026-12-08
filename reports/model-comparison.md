# Model comparison

All three models are trained on the official training split and scored once on the the official Banking77 test split (3,080 rows).
Features: the same TF-IDF matrix for all three: 10292 word 1-2 grams, min_df=2, sublinear tf, L2.
Tuning: none (Naive Bayes alpha=1.0, LinearSVC C=1.0, logistic regression C=4.0 as shipped).

| Model | Accuracy | Macro-F1 | Weighted F1 | Fit time | Probabilities |
| --- | --- | --- | --- | --- | --- |
| Multinomial Naive Bayes | 0.7990 | 0.7857 | 0.7857 | 0.0s | yes |
| LinearSVC | 0.8906 | 0.8906 | 0.8906 | 0.4s | no |
| Logistic regression (shipped) | 0.8880 | 0.8885 | 0.8885 | 4.6s | yes |

**Shipped: Logistic regression (shipped).** Logistic regression is within 0.0021 macro-F1 of the best model and is the only one of the three that returns a probability per class, which the confidence cut and the interface need; it also exports to a browser as a weight table, which a margin model does not.
