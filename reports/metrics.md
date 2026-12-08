# Measured results

Generated 2026-12-08T19:46:07+00:00 by `src/evaluate.py` on the official Banking77 test split.

| Metric | Value |
| --- | --- |
| Intent accuracy (77 classes) | 0.8880 |
| Intent macro-F1 | 0.8885 |
| Intent top-3 accuracy | 0.9675 |
| Intent top-5 accuracy | 0.9854 |
| Queue accuracy (8 queues) | 0.9536 |
| Queue macro-F1 | 0.9521 |
| Auto-routed share | 83.4% |
| Accuracy on auto-routed rows | 0.9482 |
| Accuracy on rows sent to a human | 0.5859 |
| Test rows with a near-copy in train | 446 / 3080 |
| Accuracy on rows without a near-copy | 0.8736 |

## Worst intents (support >= 20)

| Intent | Support | F1 |
| --- | --- | --- |
| balance_not_updated_after_bank_transfer | 40 | 0.705 |
| pending_transfer | 40 | 0.730 |
| card_not_working | 40 | 0.750 |
| wrong_exchange_rate_for_cash_withdrawal | 40 | 0.763 |
| top_up_failed | 40 | 0.780 |
| topping_up_by_card | 40 | 0.784 |
| verify_my_identity | 40 | 0.785 |
| card_payment_not_recognised | 40 | 0.795 |
| transfer_not_received_by_recipient | 40 | 0.795 |
| failed_transfer | 40 | 0.795 |

## Most frequent confusions

| True | Predicted | Rows |
| --- | --- | --- |
| verify_my_identity | why_verify_identity | 6 |
| pin_blocked | get_physical_card | 5 |
| top_up_reverted | top_up_failed | 5 |
| unable_to_verify_identity | verify_my_identity | 5 |
| balance_not_updated_after_bank_transfer | transfer_not_received_by_recipient | 4 |
| card_acceptance | card_not_working | 4 |
| card_payment_not_recognised | extra_charge_on_statement | 4 |
| fiat_currency_support | exchange_via_app | 4 |
| pending_top_up | top_up_failed | 4 |
| transfer_not_received_by_recipient | balance_not_updated_after_bank_transfer | 4 |
| virtual_card_not_working | card_not_working | 4 |
| virtual_card_not_working | getting_virtual_card | 4 |

## Per queue

| Queue | Support | Accuracy | Macro-F1 |
| --- | --- | --- | --- |
| Cards: issuance & delivery | 480 | 0.969 | 0.923 |
| Card payments & disputes | 560 | 0.941 | 0.905 |
| Card security & PIN | 240 | 0.942 | 0.956 |
| Transfers | 400 | 0.958 | 0.859 |
| Top-up & balance | 320 | 0.950 | 0.890 |
| Cash & ATM | 160 | 0.925 | 0.942 |
| Fees & exchange | 480 | 0.948 | 0.902 |
| Account & identity | 440 | 0.975 | 0.927 |

## Confidence bins

| Confidence | Rows | Mean confidence | Accuracy |
| --- | --- | --- | --- |
| 0.0-0.1 | 51 | 0.079 | 0.216 |
| 0.1-0.2 | 173 | 0.153 | 0.532 |
| 0.2-0.3 | 208 | 0.253 | 0.654 |
| 0.3-0.4 | 224 | 0.351 | 0.768 |
| 0.4-0.5 | 244 | 0.449 | 0.816 |
| 0.5-0.6 | 297 | 0.550 | 0.936 |
| 0.6-0.7 | 297 | 0.653 | 0.939 |
| 0.7-0.8 | 406 | 0.750 | 0.973 |
| 0.8-0.9 | 497 | 0.852 | 0.992 |
| 0.9-1.0 | 683 | 0.948 | 0.996 |

## Model comparison

Three families, same features, same split. Evaluated on the official Banking77 test split (3,080 rows). Tuning: none (Naive Bayes alpha=1.0, LinearSVC C=1.0, logistic regression C=4.0 as shipped).

| Model | Accuracy | Macro-F1 | Fit time | Probabilities |
| --- | --- | --- | --- | --- |
| Multinomial Naive Bayes | 0.7990 | 0.7857 | 0.0s | yes |
| LinearSVC | 0.8906 | 0.8906 | 0.4s | no |
| Logistic regression (shipped) | 0.8880 | 0.8885 | 4.6s | yes |

**Shipped: Logistic regression (shipped).** Logistic regression is within 0.0021 macro-F1 of the best model and is the only one of the three that returns a probability per class, which the confidence cut and the interface need; it also exports to a browser as a weight table, which a margin model does not.
