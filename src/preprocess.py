"""Text cleaning. The browser re-implements `clean_text` in web/app.js.

If you change a rule here, change it there too and run `make verify`; the
parity check fails loudly when the two drift apart.
"""
from __future__ import annotations

import json
import re
import unicodedata

import duckdb
import pandas as pd

from config import DATA_RAW, INTENT_TO_QUEUE

_WS = re.compile(r"\s+")

# Arabic diacritics and tatweel. Banking77 is English, but the cleaning rules are
# script-neutral so that Arabic input is normalised the same way before the model
# rejects it (the demo tells the user it is out of scope instead of guessing).
_AR_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_AR_MAP = str.maketrans({"\u0623": "\u0627", "\u0625": "\u0627", "\u0622": "\u0627",
                         "\u0649": "\u064a", "\u0626": "\u064a", "\u0624": "\u0648",
                         "\u0629": "\u0647"})


def clean_text(text: str) -> str:
    """NFKC -> strip Arabic diacritics -> lowercase -> collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\\n", " ")
    text = _AR_DIACRITICS.sub("", text)
    text = text.translate(_AR_MAP)
    text = text.lower()
    return _WS.sub(" ", text).strip()


def label_map() -> dict[int, str]:
    """label id -> intent name, normalised to the keys used in config.QUEUES."""
    raw = [json.loads(line) for line in (DATA_RAW / "banking77_label_names.jsonl").open()]
    out = {}
    for row in raw:
        name = row["label_text"].strip().lower().rstrip("?")
        out[int(row["label"])] = name
    return out


def _load(split: str, names: dict[int, str]) -> pd.DataFrame:
    path = DATA_RAW / f"banking77_{split}.parquet"
    df = duckdb.connect().execute(f"select * from '{path}'").df()
    df["intent"] = df["label"].map(names)
    unknown = set(df["intent"]) - set(INTENT_TO_QUEUE)
    if unknown:
        raise ValueError(f"{split}: intents missing from the queue taxonomy: {sorted(unknown)}")
    df["queue"] = df["intent"].map(INTENT_TO_QUEUE)
    df["text_raw"] = df["text"]
    df["text"] = df["text"].map(clean_text)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    return df


def load_train() -> pd.DataFrame:
    return _load("train", label_map())


def load_test() -> pd.DataFrame:
    return _load("test", label_map())
