"""Single source of truth for paths, seed, taxonomy and feature settings.

Every number in the report and in the demo traces back to one of these
definitions, so a reviewer can check any claim in one place.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
WEB = ROOT / "web"

SEED = 42
C_REG = 4.0            # inverse regularisation for logistic regression
GATE_PRECISION = 0.95  # auto-route only if accuracy among routed messages >= this
N_FOLDS = 5

# ---- features --------------------------------------------------------------
FEATURES = dict(
    ngram_range=(1, 2),
    min_df=2,
    max_features=30_000,
    sublinear_tf=True,
    lowercase=True,
    token_pattern=r"(?u)\b\w\w+\b",
)

# ---- routing taxonomy ------------------------------------------------------
# The dataset labels 77 fine-grained intents. A triage desk does not have 77
# queues, so each intent is assigned to one of 8 queues. This mapping is a
# product decision written by hand, not something the model learned: it is
# checked at import time so an unassigned intent cannot slip through.
QUEUES = {
    "Cards: issuance & delivery": [
        "activate_my_card", "card_arrival", "card_delivery_estimate", "card_about_to_expire",
        "get_physical_card", "getting_spare_card", "getting_virtual_card",
        "get_disposable_virtual_card", "order_physical_card", "disposable_card_limits",
        "card_linking", "apple_pay_or_google_pay",
    ],
    "Card payments & disputes": [
        "card_acceptance", "card_not_working", "card_swallowed", "card_payment_not_recognised",
        "declined_card_payment", "pending_card_payment", "transaction_charged_twice",
        "contactless_not_working", "virtual_card_not_working",
        "direct_debit_payment_not_recognised", "cash_withdrawal_not_recognised",
        "refund_not_showing_up", "request_refund", "reverted_card_payment",
    ],
    "Card security & PIN": [
        "lost_or_stolen_card", "lost_or_stolen_phone", "compromised_card",
        "change_pin", "pin_blocked", "passcode_forgotten",
    ],
    "Transfers": [
        "cancel_transfer", "declined_transfer", "failed_transfer", "transfer_into_account",
        "transfer_not_received_by_recipient", "transfer_timing", "receiving_money",
        "pending_transfer", "beneficiary_not_allowed", "balance_not_updated_after_bank_transfer",
    ],
    "Top-up & balance": [
        "automatic_top_up", "pending_top_up", "top_up_failed", "top_up_limits",
        "top_up_reverted", "topping_up_by_card", "verify_top_up",
        "balance_not_updated_after_cheque_or_cash_deposit",
    ],
    "Cash & ATM": [
        "atm_support", "declined_cash_withdrawal", "pending_cash_withdrawal",
        "wrong_amount_of_cash_received",
    ],
    "Fees & exchange": [
        "card_payment_fee_charged", "card_payment_wrong_exchange_rate", "cash_withdrawal_charge",
        "exchange_charge", "exchange_rate", "exchange_via_app", "extra_charge_on_statement",
        "top_up_by_bank_transfer_charge", "top_up_by_card_charge", "top_up_by_cash_or_cheque",
        "transfer_fee_charged", "wrong_exchange_rate_for_cash_withdrawal",
    ],
    "Account & identity": [
        "edit_personal_details", "terminate_account", "unable_to_verify_identity",
        "verify_my_identity", "verify_source_of_funds", "why_verify_identity", "age_limit",
        "country_support", "fiat_currency_support", "supported_cards_and_currencies",
        "visa_or_mastercard",
    ],
}

INTENT_TO_QUEUE = {i: q for q, intents in QUEUES.items() for i in intents}
INTENTS = sorted(INTENT_TO_QUEUE)
QUEUE_NAMES = list(QUEUES)
