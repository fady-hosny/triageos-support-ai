/* Parity harness: run the browser inference over a list of tickets and print the
 * results as JSON. src/verify_export.py calls this and compares against the
 * Python implementation of the same spec.
 *
 * usage: node tests/parity.js input.json output.json
 */
'use strict';
const fs = require('fs');
const path = require('path');

const spec = require(path.join(__dirname, '..', 'web', 'model.js'));
const Triage = require(path.join(__dirname, '..', 'web', 'triage.js'));

const inputPath = process.argv[2];
const outputPath = process.argv[3];
if (!inputPath || !outputPath) {
  console.error('usage: node tests/parity.js input.json output.json');
  process.exit(2);
}

const model = Triage.load(spec);
const rows = JSON.parse(fs.readFileSync(inputPath, 'utf8'));
const out = rows.map((row) => {
  const p = model.predict(row.text, 5);
  return {
    intent: p.intent,
    confidence: p.confidence,
    top: p.top.map((t) => ({ intent: t.intent, probability: t.probability })),
    terms: p.terms,
  };
});
fs.writeFileSync(outputPath, JSON.stringify(out));
console.log(JSON.stringify({ rows: out.length, model_features: spec.vocab.length }));
