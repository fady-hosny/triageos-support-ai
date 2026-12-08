# Exploratory analysis

## 1. Shape and hygiene

| Check | Train | Test |
| --- | --- | --- |
| Rows | 10,003 | 3,080 |
| Distinct messages | 9,999 | 3,079 |
| Exact duplicate messages | 4 | 1 |
| Empty messages | 0 | — |

No exact duplicates survive cleaning, so every test row is a distinct message. Near-duplicates are a separate finding and are counted in section 5.

## 2. Label distribution

- 77 intents, mapped by hand onto 8 queues.
- Rows per intent: min 35, median 127, max 187.
- Most frequent intent: `card_payment_fee_charged` (187 rows). Least frequent: `contactless_not_working` (35 rows).
- Every intent appears in both splits, so no class is unmeasured.

| Queue | Train rows | Share | Intents |
| --- | --- | --- | --- |
| Cards: issuance & delivery | 1,489 | 14.9% | 12 |
| Card payments & disputes | 1,797 | 18.0% | 14 |
| Card security & PIN | 631 | 6.3% | 6 |
| Transfers | 1,409 | 14.1% | 10 |
| Top-up & balance | 1,074 | 10.7% | 8 |
| Cash & ATM | 583 | 5.8% | 4 |
| Fees & exchange | 1,722 | 17.2% | 12 |
| Account & identity | 1,298 | 13.0% | 11 |

Figure: `reports/figures/01_intent_support.png` shows the 20 thinnest intents. The thinnest intents are where the error rate concentrates, which is why the report lists per-intent F1 with support next to it.

## 3. Message length

| Statistic | Train | Test |
| --- | --- | --- |
| Mean words | 11.9 | 11.0 |
| Median words | 10 | 9 |
| 95th percentile words | 29 | 24 |
| Mean characters | 59 | 54 |

Messages are short: the median is a single sentence. That is why word 1-2 grams are enough, and why a long multi-issue ticket is a stated limitation rather than a solved case. Figure: `reports/figures/02_length_distribution.png`.

## 4. Vocabulary

- 107,638 tokens, 2,320 distinct types in the training split.
- A message uses 12 words on average, of which the vectoriser keeps the ones at least two characters long and present in at least two messages.
- Most common tokens: `my`, `to`, `the`, `card`, `is`, `can`, `it`, `do`, `for`, `what`, `how`, `why`.

Stop-word-like tokens (`the`, `my`, `i`) appear everywhere, so they carry almost no weight in the fitted model; the evidence panel in the app shows what actually moved each decision.

## 5. Near-duplicates across the split

- Rule: cosine similarity of character 4-grams >= 0.90 against any training row.
- 446 of 3,080 test rows (14.5%) have a near-copy in the training split.
- Accuracy on those rows: 0.9731. Accuracy on the 2,634 rows without one: 0.8736.

This is the honest correction to the headline score and the number to quote when someone asks whether the model is memorising.

## 6. What separates the queues

For each queue, the terms with the largest mean weight across the intents in that queue. This is read off the fitted model, so it is a description of what the classifier uses, not a guess about the domain.

| Queue | Highest-weight terms |
| --- | --- |
| Cards: issuance & delivery | `card`, `cards`, `virtual`, `new card`, `new`, `disposable` |
| Card payments & disputes | `payment`, `refund`, `my card`, `card`, `back`, `card payment` |
| Card security & PIN | `pin`, `stolen`, `my pin`, `someone`, `my`, `passcode` |
| Transfers | `transfer`, `my transfer`, `money`, `transfers`, `transferred`, `transaction` |
| Top-up & balance | `top`, `up`, `top up`, `my top`, `deposited`, `topped` |
| Cash & ATM | `atm`, `cash`, `withdrawal`, `withdraw`, `the atm`, `atms` |
| Fees & exchange | `fee`, `exchange`, `charged`, `fees`, `charge`, `rate` |
| Account & identity | `identity`, `my identity`, `do you`, `you`, `id`, `account` |

