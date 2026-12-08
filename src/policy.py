"""The routing policy the reply template is assembled from.

This is a small, hand-written document, not a model. Each queue names the team
that owns it, the first-response target, the facts an agent needs before working
the case, and the condition that forces escalation. The demo quotes these fields
verbatim and labels every line of the reply with the field it came from, so a
reviewer can check the reply against this file.
"""

POLICY = {
    "Cards: issuance & delivery": {
        "owner": "Card Operations",
        "first_response_hours": 8,
        "required_info": [
            "the delivery address on file",
            "the date the card was requested",
            "the delivery window shown in the app",
        ],
        "escalate_if": "the card is marked delivered but has not arrived",
        "escalation_team": "Card Operations, same business day",
    },
    "Card payments & disputes": {
        "owner": "Disputes Team",
        "first_response_hours": 4,
        "required_info": [
            "the transaction date and amount",
            "the merchant name as it appears on the statement",
            "whether the card was present at the time",
        ],
        "escalate_if": "the amount is duplicated or the merchant is unknown",
        "escalation_team": "Fraud and Disputes, within 2 hours",
    },
    "Card security & PIN": {
        "owner": "Card Security",
        "first_response_hours": 1,
        "required_info": [
            "the last four digits of the card",
            "the time and place the card was last used",
            "whether a replacement has already been ordered",
        ],
        "escalate_if": "the card is reported lost, stolen or used by someone else",
        "escalation_team": "Card Security, immediate block and call-back",
    },
    "Transfers": {
        "owner": "Payments Operations",
        "first_response_hours": 4,
        "required_info": [
            "the transfer reference",
            "the amount and currency",
            "the recipient's name as entered",
        ],
        "escalate_if": "the transfer is stuck in a pending state for more than one business day",
        "escalation_team": "Payments Operations, same business day",
    },
    "Top-up & balance": {
        "owner": "Accounts Operations",
        "first_response_hours": 8,
        "required_info": [
            "the top-up method used",
            "the amount and the time it was sent",
            "the balance shown before and after",
        ],
        "escalate_if": "money left the source account but the balance did not change",
        "escalation_team": "Accounts Operations, with the payment provider reference",
    },
    "Cash & ATM": {
        "owner": "Cash Operations",
        "first_response_hours": 8,
        "required_info": [
            "the ATM location or identifier",
            "the date, time and amount of the withdrawal",
            "the amount dispensed versus the amount requested",
        ],
        "escalate_if": "cash was dispensed incorrectly or the card was retained by the machine",
        "escalation_team": "Cash Operations, with the ATM reconciliation report",
    },
    "Fees & exchange": {
        "owner": "Fees and FX Desk",
        "first_response_hours": 12,
        "required_info": [
            "the charge description as shown on the statement",
            "the amount and the date",
            "the currency pair and rate applied, if the charge is a conversion",
        ],
        "escalate_if": "the fee is not listed in the published tariff",
        "escalation_team": "Fees and FX Desk, with the tariff reference",
    },
    "Account & identity": {
        "owner": "Onboarding and KYC",
        "first_response_hours": 12,
        "required_info": [
            "the email address registered on the account",
            "which verification step is failing",
            "any document reference already uploaded",
        ],
        "escalate_if": "verification has failed more than twice on the same document",
        "escalation_team": "KYC review, manual check within one business day",
    },
}
