"""Prove the browser model is the same model Python scored.

Run:  python3 src/verify_export.py

Two checks, both must pass:
  1. parity  - the JavaScript inference in web/triage.js and the Python inference
               in src/js_model.py produce the same intent and the same
               probabilities (within 1e-9) on 300 held-out tickets.
  2. accuracy - the exported file scores the same accuracy on the full test split
               as the scikit-learn model in artifacts/metrics.json.

Writes artifacts/parity.json so the claim is auditable after the run.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from config import ARTIFACTS, ROOT
from js_model import ExportedModel
from preprocess import load_test

PARITY_ROWS = 300
TOLERANCE = 1e-9


def main() -> int:
    model_js = ROOT / "web" / "model.js"
    triage_js = ROOT / "web" / "triage.js"
    for path in (model_js, triage_js):
        if not path.exists():
            raise SystemExit(f"missing {path}: run `python3 src/export_web.py` first")

    test_df = load_test()
    rows = test_df.head(PARITY_ROWS)
    payload = [{"text": t} for t in rows["text"]]

    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "in.json"
        out_path = Path(tmp) / "out.json"
        spec_path = Path(tmp) / "spec.json"
        in_path.write_text(json.dumps(payload))
        # ask node for exactly the object the page loads, so Python cannot drift
        subprocess.run(
            ["node", "-e",
             "const s=require('./web/model.js');require('fs').writeFileSync(process.argv[1],JSON.stringify(s))",
             str(spec_path)],
            check=True, cwd=str(ROOT), capture_output=True, text=True,
        )
        proc = subprocess.run(
            ["node", str(ROOT / "tests" / "parity.js"), str(in_path), str(out_path)],
            capture_output=True, text=True, cwd=str(ROOT),
        )
        if proc.returncode != 0:
            raise SystemExit(f"node failed:\n{proc.stdout}\n{proc.stderr}")
        js_results = json.loads(out_path.read_text())
        spec = json.loads(spec_path.read_text())

    # Python side: load the same JSON the page loads
    py_model = ExportedModel(spec)

    intent_mismatches, max_prob_diff = [], 0.0
    for row, js in zip(rows.itertuples(index=False), js_results):
        py = py_model.predict(row.text, top_k=5)
        if py["intent"] != js["intent"]:
            intent_mismatches.append({"text": row.text, "python": py["intent"], "js": js["intent"]})
        for a, b in zip(py["top"], js["top"]):
            max_prob_diff = max(max_prob_diff, abs(a["probability"] - b["probability"]))

    # Full-split accuracy of the exported file, measured with the Python mirror
    correct = sum(py_model.predict(t, top_k=1)["intent"] == g
                  for t, g in zip(test_df["text"], test_df["intent"]))
    accuracy = correct / len(test_df)
    metrics = json.loads((ARTIFACTS / "metrics.json").read_text())

    report = {
        "parity_rows": len(js_results),
        "intent_mismatches": len(intent_mismatches),
        "max_probability_difference": max_prob_diff,
        "tolerance": TOLERANCE,
        "parity_passed": not intent_mismatches and max_prob_diff <= TOLERANCE,
        "exported_accuracy": accuracy,
        "sklearn_accuracy": metrics["intent"]["accuracy"],
        "accuracy_gap": accuracy - metrics["intent"]["accuracy"],
        "examples_of_mismatch": intent_mismatches[:5],
    }
    (ARTIFACTS / "parity.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    if not report["parity_passed"]:
        print("\nFAIL: browser and Python inference disagree")
        return 1
    if abs(report["accuracy_gap"]) > 1e-9:
        print("\nFAIL: exported file does not reproduce the measured accuracy")
        return 1
    print("\nOK: browser inference matches Python, exported accuracy matches metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
