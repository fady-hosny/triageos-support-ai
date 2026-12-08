/* Inference for the exported Banking77 model.
 *
 * This file is the browser half of the parity check: src/js_model.py implements
 * exactly the same arithmetic in Python and tests/test_parity.py asserts the two
 * agree on 300 held-out tickets. Keep the two files in step.
 *
 * No network, no dependencies, no framework.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) { module.exports = factory(); }
  else { root.Triage = factory(); }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  var AR_DIACRITICS = /[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]/g;
  var AR_MAP = { '\u0623': '\u0627', '\u0625': '\u0627', '\u0622': '\u0627',
                 '\u0649': '\u064A', '\u0626': '\u064A', '\u0624': '\u0648',
                 '\u0629': '\u0647' };
  var TOKEN = /[\p{L}\p{N}_]{2,}/gu;

  function cleanText(text) {
    if (typeof text !== 'string') return '';
    var s = text.normalize('NFKC');
    s = s.replace(/\\n/g, ' ').replace(/\\r/g, ' ');
    s = s.replace(AR_DIACRITICS, '');
    s = s.replace(/[\u0623\u0625\u0622\u0649\u0626\u0624\u0629]/g, function (c) { return AR_MAP[c]; });
    s = s.toLowerCase();
    return s.replace(/\s+/g, ' ').trim();
  }

  function tokenize(text) {
    var m = text.match(TOKEN);
    return m || [];
  }

  function termCounts(text) {
    var toks = tokenize(text);
    var counts = Object.create(null);
    var i, key;
    for (i = 0; i < toks.length; i++) {
      key = toks[i];
      counts[key] = (counts[key] || 0) + 1;
    }
    for (i = 0; i + 1 < toks.length; i++) {
      key = toks[i] + ' ' + toks[i + 1];
      counts[key] = (counts[key] || 0) + 1;
    }
    return counts;
  }

  function decodeBase64(b64) {
    var bin = (typeof atob === 'function') ? atob(b64)
      : Buffer.from(b64, 'base64').toString('binary');
    var bytes = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return bytes;
  }

  function load(spec) {
    var nFeat = spec.vocab.length;
    var nClass = spec.classes.length;
    var index = Object.create(null);
    for (var i = 0; i < nFeat; i++) index[spec.vocab[i]] = i;

    var bytes = decodeBase64(spec.weights_b64);
    var buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
    var all = new Int16Array(buffer);
    var rows = [];
    for (var c = 0; c < nClass; c++) rows.push(all.subarray(c * nFeat, (c + 1) * nFeat));

    var intentToQueue = spec.taxonomy.intent_to_queue;
    var queues = spec.taxonomy.queues;

    function vector(text) {
      var counts = termCounts(text);
      var idx = [], val = [];
      var norm = 0;
      for (var feat in counts) {
        var j = index[feat];
        if (j === undefined) continue;
        var v = (1 + Math.log(counts[feat])) * spec.idf[j];
        idx.push(j); val.push(v); norm += v * v;
      }
      norm = Math.sqrt(norm);
      if (norm > 0) for (var k = 0; k < val.length; k++) val[k] /= norm;
      return { idx: idx, val: val, norm: norm };
    }

    function logits(vec) {
      var out = spec.bias.slice();
      for (var c = 0; c < nClass; c++) {
        var row = rows[c], s = out[c];
        for (var k = 0; k < vec.idx.length; k++) {
          s += row[vec.idx[k]] * spec.weight_scale * vec.val[k];
        }
        out[c] = s;
      }
      return out;
    }

    function predict(text, topK) {
      topK = topK || 5;
      var clean = cleanText(text);
      var vec = vector(clean);
      var z = logits(vec);
      var max = Math.max.apply(null, z);
      var sum = 0, probs = new Array(nClass), i;
      for (i = 0; i < nClass; i++) { probs[i] = Math.exp(z[i] - max); sum += probs[i]; }
      for (i = 0; i < nClass; i++) probs[i] /= sum;

      var order = probs.map(function (p, j) { return j; })
        .sort(function (a, b) { return probs[b] - probs[a]; }).slice(0, topK);
      var top = order.map(function (j) {
        return { intent: spec.classes[j], queue: intentToQueue[spec.classes[j]], probability: probs[j] };
      });
      var confidence = top[0].probability;
      return {
        text: clean,
        intent: top[0].intent,
        queue: top[0].queue,
        confidence: confidence,
        top: top,
        routed: confidence >= spec.gate.threshold,
        terms: vec.idx.length,
      };
    }

    function explain(prediction, k) {
      k = k || 8;
      var vec = vector(prediction.text);
      var c = spec.classes.indexOf(prediction.intent);
      var row = rows[c];
      var items = [];
      for (var i = 0; i < vec.idx.length; i++) {
        var j = vec.idx[i];
        items.push({ feature: spec.vocab[j], tfidf: vec.val[i],
                     contribution: row[j] * spec.weight_scale * vec.val[i] });
      }
      items.sort(function (a, b) { return Math.abs(b.contribution) - Math.abs(a.contribution); });
      return items.slice(0, k);
    }

    function reply(prediction, ticketRef) {
      var q = queues[prediction.queue];
      var base = 'queues["' + prediction.queue + '"]';
      var hours = q.first_response_hours;
      var lines = [];
      lines.push({ text: 'Hello,', source: '', sourcePath: '' });
      lines.push({
        text: prediction.routed
          ? 'Your message has been routed to ' + q.owner + ' as "' + prediction.queue +
            '" (intent: ' + prediction.intent.replace(/_/g, ' ') + ').'
          : 'Suggested queue: "' + prediction.queue + '" (' + q.owner + '), intent ' +
            prediction.intent.replace(/_/g, ' ') + '. An agent confirms the routing before anything is sent.',
        source: 'owner',
        sourcePath: base + '.owner',
      });
      lines.push({ text: 'To work the case we need:', source: 'required_info',
                   sourcePath: base + '.required_info' });
      for (var i = 0; i < q.required_info.length; i++) {
        lines.push({ text: '  - ' + q.required_info[i], source: 'required_info[' + i + ']',
                     sourcePath: base + '.required_info[' + i + ']' });
      }
      lines.push({
        text: 'First response target: ' + hours + ' business ' + (hours === 1 ? 'hour' : 'hours') + '.',
        source: 'first_response_hours',
        sourcePath: base + '.first_response_hours',
      });
      lines.push({
        text: 'If ' + q.escalate_if + ', the case goes to ' + q.escalation_team + '.',
        source: 'escalate_if',
        sourcePath: base + '.escalate_if',
      });
      if (!prediction.routed) {
        lines.push({
          text: 'Confidence ' + (prediction.confidence * 100).toFixed(1) + '% is below the ' +
                (spec.gate.threshold * 100).toFixed(1) + '% auto-route cut, so an agent checks the routing first.',
          source: 'gate.threshold',
          sourcePath: 'gate.threshold',
        });
      }
      lines.push({ text: 'Reference: ' + ticketRef, source: '', sourcePath: '' });
      return lines;
    }

    return {
      spec: spec,
      predict: predict,
      explain: explain,
      reply: reply,
      cleanText: cleanText,
      vector: vector,
    };
  }

  function scriptMix(text) {
    var letters = text.match(/\p{L}/gu) || [];
    if (!letters.length) return { arabic: 0, latin: 0 };
    var arabic = 0;
    for (var i = 0; i < letters.length; i++) {
      var c = letters[i].codePointAt(0);
      if (c >= 0x0600 && c <= 0x06FF) arabic++;
    }
    return { arabic: arabic / letters.length, latin: 1 - arabic / letters.length };
  }

  return { load: load, cleanText: cleanText, termCounts: termCounts, scriptMix: scriptMix };
});
