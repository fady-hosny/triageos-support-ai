"""Download the two public files this project trains and evaluates on.

Run:  python3 src/fetch_data.py

Both are public and unauthenticated; the checksums pin the exact bytes that
produced artifacts/metrics.json so a reviewer can reproduce the numbers.
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request

from config import DATA_RAW

HF = "https://huggingface.co/datasets"

SOURCES = {
    "banking77_train.parquet": {
        "url": f"{HF}/PolyAI/banking77/resolve/main/data/train-00000-of-00001.parquet",
        "sha256": "8dc89b87a188509c42cce5a086e8f7c1ff4a225bdd9ae3f23e6cdfa5806e363a",
        "page": "https://huggingface.co/datasets/PolyAI/banking77",
        "license": "CC BY 4.0",
        "what": "10,003 real customer support messages to a retail bank, labelled with 77 intents (official training split)",
    },
    "banking77_test.parquet": {
        "url": f"{HF}/PolyAI/banking77/resolve/main/data/test-00000-of-00001.parquet",
        "sha256": "1f40f777c33f0edfa6c530ff84fe2878db6490838c12d22d036f626948905341",
        "page": "https://huggingface.co/datasets/PolyAI/banking77",
        "license": "CC BY 4.0",
        "what": "3,080 messages, official test split, never used for training or tuning",
    },
    "banking77_label_names.jsonl": {
        "url": f"{HF}/mteb/banking77/resolve/main/test.jsonl",
        "sha256": "fb1b0043ded745b8767687084786e6dd0a5f0ce03243b6131992a1c7ae2c2595",
        "page": "https://huggingface.co/datasets/mteb/banking77",
        "license": "CC BY 4.0",
        "what": "label id -> intent name map (the PolyAI parquet ships integer labels only)",
    },
}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    for name, meta in SOURCES.items():
        dest = DATA_RAW / name
        if dest.exists() and sha256(dest) == meta["sha256"]:
            print(f"[ok]   {name} already present and verified")
            continue
        print(f"[get]  {name} <- {meta['url']}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(meta["url"], tmp)
        got = sha256(tmp)
        if got != meta["sha256"]:
            tmp.unlink(missing_ok=True)
            print(f"[fail] {name}: checksum mismatch\n  expected {meta['sha256']}\n  got      {got}", file=sys.stderr)
            return 1
        tmp.replace(dest)
        print(f"[ok]   {name} ({dest.stat().st_size / 1e3:.0f} kB) verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
