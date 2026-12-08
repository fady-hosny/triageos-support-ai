/* Page glue: reads the exported spec, renders one decision at a time.
 * All inference happens in triage.js; all numbers come from model.js. */
(function () {
  'use strict';

  var spec = window.TRIAGE_MODEL;
  var model = window.Triage.load(spec);
  var measured = spec.measured;
  var $ = function (id) { return document.getElementById(id); };
  var pct = function (x, d) { return (x * 100).toFixed(d === undefined ? 2 : d) + '%'; };
  var fixed = function (x, d) { return Number(x).toFixed(d === undefined ? 4 : d); };
  var int = function (n) { return Number(n).toLocaleString('en-US'); };
  var el = function (tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  };
  var lastReply = '';
  var loadedExample = null;

  /* ---------- static panels, filled from the measured block ---------- */
  function renderHeader() {
    $('chip-intent').textContent = fixed(measured.intent.accuracy);
    $('chip-queue').textContent = fixed(measured.queue.accuracy);
    $('chip-n').textContent = String(measured.dataset.test_rows);
    $('buildmeta').textContent = [
      'banking77',
      'tf-idf 1-2g',
      'logreg',
      spec.classes.length + ' intents / ' + Object.keys(spec.taxonomy.queues).length + ' queues',
      int(spec.vocab.length) + ' features',
      spec.created_at.slice(0, 10),
    ].join(' · ');
  }

  function row(label, value, cls) {
    var tr = el('tr');
    tr.appendChild(el('td', cls || '', label));
    tr.appendChild(el('td', 'num', value));
    return tr;
  }

  function renderMeasured() {
    var t = $('metrics-table').querySelector('tbody');
    t.innerHTML = '';
    t.appendChild(row('Intent accuracy (77 classes)', fixed(measured.intent.accuracy)));
    t.appendChild(row('Intent macro-F1', fixed(measured.intent.macro_f1)));
    t.appendChild(row('Intent top-3 accuracy', fixed(measured.intent.top3_accuracy)));
    t.appendChild(row('Queue accuracy (8 queues)', fixed(measured.queue.accuracy)));
    t.appendChild(row('Queue macro-F1', fixed(measured.queue.macro_f1)));
    t.appendChild(row('Auto-route cut (confidence)', pct(spec.gate.threshold, 1)));
    t.appendChild(row('Rows auto-routed', pct(measured.gate.coverage, 1)));
    t.appendChild(row('Accuracy on auto-routed rows', fixed(measured.gate.accuracy_when_routed)));
    t.appendChild(row('Accuracy on rows sent to a human', fixed(measured.gate.accuracy_on_review_rows)));

    var e = $('error-table').querySelector('tbody');
    e.innerHTML = '';
    var head = el('tr');
    head.appendChild(el('th', '', 'Worst intents (support ≥ 20)'));
    head.appendChild(el('th', 'num', 'F1'));
    e.appendChild(head);
    measured.worst_intents.slice(0, 5).forEach(function (r) {
      e.appendChild(row(r.intent + '  (n=' + r.support + ')', fixed(r.f1, 3)));
    });
    var head2 = el('tr');
    head2.appendChild(el('th', '', 'Most frequent confusions'));
    head2.appendChild(el('th', 'num', 'Rows'));
    e.appendChild(head2);
    measured.confusions.slice(0, 5).forEach(function (c) {
      e.appendChild(row(c.true + ' → ' + c.predicted, String(c.count)));
    });

    var q = $('queue-table').querySelector('tbody');
    q.innerHTML = '';
    measured.per_queue.forEach(function (r) {
      var tr = el('tr');
      tr.appendChild(el('td', '', r.queue));
      tr.appendChild(el('td', 'num', String(r.support)));
      tr.appendChild(el('td', 'num', fixed(r.accuracy)));
      tr.appendChild(el('td', 'num', fixed(r.macro_f1)));
      q.appendChild(tr);
    });

    $('measured-meta').textContent = 'generated ' + measured.generated_at.replace('T', ' ').replace('+00:00', ' UTC');
    $('measured-note').textContent =
      'Official Banking77 test split (' + measured.dataset.test_rows + ' rows), never used for fitting or tuning. ' +
      'The auto-route cut was chosen on 5-fold out-of-fold predictions over the ' +
      measured.dataset.train_rows + ' training rows. ' +
      'Near-duplicate check: ' + measured.near_duplicate.test_rows_with_near_copy_in_train +
      ' test rows share a character 4-gram cosine ≥ 0.90 with a training row; accuracy on the ' +
      measured.near_duplicate.n_unseen_rows + ' rows without one is ' +
      fixed(measured.near_duplicate.accuracy_on_unseen_rows) + '.';
  }

  function renderModelCard() {
    var t = $('card-table').querySelector('tbody');
    t.innerHTML = '';
    var parity = spec.parity
      ? spec.parity.rows + '/' + spec.parity.rows + ' intents identical, max Δp ' +
        spec.parity.max_probability_difference.toExponential(1)
      : 'run `make verify` to record it';
    var binary = (spec.weights_b64.length * 3 / 4) / 1e6;
    var size = binary.toFixed(2) + ' MB int16 (' + (spec.weights_b64.length / 1e6).toFixed(2) + ' MB as base64 text)';
    [
      ['Dataset', measured.dataset.name + ' (PolyAI), ' + measured.dataset.license],
      ['Rows', int(measured.dataset.train_rows) + ' train / ' + int(measured.dataset.test_rows) + ' test'],
      ['Classes', spec.classes.length + ' intents in ' + Object.keys(spec.taxonomy.queues).length + ' queues'],
      ['Features', int(spec.vocab.length) + ' word 1-2 grams, sublinear tf-idf, L2'],
      ['Classifier', 'multinomial logistic regression, C=' + measured.model.C],
      ['Auto-route cut', pct(spec.gate.threshold, 1) + ' confidence, 5-fold out-of-fold'],
      ['Browser vs Python', parity],
      ['Weights', size],
    ].forEach(function (pair) { t.appendChild(row(pair[0], pair[1])); });
  }

  /* ---------- one decision ---------- */
  function renderDecision(prediction, ref) {
    $('s-queue').textContent = prediction.queue;
    $('s-intent').textContent = prediction.intent;
    $('s-conf').textContent = pct(prediction.confidence, 1);
    var route = $('s-route');
    route.innerHTML = '';
    var badge = el('span', 'badge ' + (prediction.routed ? 'ok' : 'warn'),
                   prediction.routed ? 'auto-route' : 'human review');
    route.appendChild(badge);

    var tbody = $('top-table').querySelector('tbody');
    tbody.innerHTML = '';
    prediction.top.forEach(function (item, i) {
      var tr = el('tr');
      tr.appendChild(el('td', 'num', String(i + 1)));
      tr.appendChild(el('td', 'mono', item.intent));
      tr.appendChild(el('td', '', item.queue));
      var td = el('td', 'num bar-cell');
      var bar = el('span', 'bar');
      bar.style.width = Math.max(0.5, item.probability * 100).toFixed(1) + '%';
      var val = el('span', '', pct(item.probability, 1));
      td.appendChild(bar); td.appendChild(val);
      tr.appendChild(td);
      tbody.appendChild(tr);
    });

    $('decision-meta').textContent = 'ref ' + ref + ' · ' + prediction.terms + ' features matched';
    $('decision-note').textContent = prediction.routed
      ? 'Confidence is above the ' + pct(spec.gate.threshold, 1) + ' auto-route cut, so this goes to ' +
        prediction.queue + ' without a human check. On the held-out split that path was right ' +
        fixed(measured.gate.accuracy_when_routed) + ' of the time.'
      : 'Confidence is below the ' + pct(spec.gate.threshold, 1) + ' auto-route cut, so an agent confirms ' +
        'the queue first. On the held-out split, rows that fell below the cut were right only ' +
        fixed(measured.gate.accuracy_on_review_rows) + ' of the time.';
  }

  function renderEvidence(prediction) {
    var items = model.explain(prediction, 8);
    var tbody = $('why-table').querySelector('tbody');
    tbody.innerHTML = '';
    if (!items.length) {
      var empty = el('tr');
      empty.appendChild(el('td', '', 'No vocabulary feature from this message is in the model.'));
      tbody.appendChild(empty);
    }
    items.forEach(function (it) {
      var tr = el('tr');
      tr.appendChild(el('td', 'mono', it.feature));
      tr.appendChild(el('td', 'num', fixed(it.tfidf, 4)));
      tr.appendChild(el('td', 'num', (it.contribution >= 0 ? '+' : '') + fixed(it.contribution, 3)));
      tbody.appendChild(tr);
    });
    $('why-note').textContent = 'Contribution = weight for "' + prediction.intent +
      '" × tf-idf value. Summed with the other ' + (spec.vocab.length - items.length) +
      ' features and a bias term, these give the logit that softmax turns into the probabilities above.';
  }

  function renderReply(prediction, ref) {
    var lines = model.reply(prediction, ref);
    var tbody = $('reply-table').querySelector('tbody');
    tbody.innerHTML = '';
    lines.forEach(function (line) {
      var tr = el('tr');
      tr.appendChild(el('td', '', line.text));
      var src = el('td', 'src', line.source);
      if (line.sourcePath) src.title = line.sourcePath;
      tr.appendChild(src);
      tbody.appendChild(tr);
    });
    lastReply = lines.map(function (l) { return l.text; }).join('\n');
  }

  /* ---------- input handling ---------- */
  function setStatus(text) {
    $('input-status').textContent = text || '';
  }

  function classify() {
    var text = $('input').value;
    var notice = $('scriptnotice');
    var mix = window.Triage.scriptMix(text);
    if (mix.arabic >= 0.3) {
      notice.hidden = false;
      notice.textContent = 'This message is mostly Arabic script. The model was trained on English only, ' +
        'so the routing below is not meaningful. See README.md, section "Arabic input".';
    } else {
      notice.hidden = true;
    }
    if (!text.trim()) {
      setStatus('Nothing to classify yet.');
      return;
    }
    if (loadedExample) {
      setStatus('dataset label: ' + loadedExample.intent + ' (' + loadedExample.queue + ')');
    } else {
      setStatus('');
    }
    var ref = 'T-' + Date.now().toString(36).toUpperCase();
    var prediction = model.predict(text, 5);
    renderDecision(prediction, ref);
    renderEvidence(prediction);
    renderReply(prediction, ref);
  }

  function renderExamples() {
    var sel = $('examples');
    spec.samples.forEach(function (s, i) {
      var o = document.createElement('option');
      o.value = String(i);
      o.textContent = s.intent + ' — ' + s.text.slice(0, 44) + (s.text.length > 44 ? '…' : '');
      sel.appendChild(o);
    });
    sel.addEventListener('change', function () {
      if (sel.value === '') { loadedExample = null; return; }
      loadedExample = spec.samples[Number(sel.value)];
      $('input').value = loadedExample.text;
      updateCounter();
      classify();
    });
  }

  function updateCounter() {
    var v = $('input').value;
    $('counter').textContent = v.length + ' chars · ' + (v.trim() ? v.trim().split(/\s+/).length : 0) + ' words';
  }

  document.addEventListener('DOMContentLoaded', function () {
    renderHeader();
    renderMeasured();
    renderModelCard();
    renderExamples();
    updateCounter();

    $('run').addEventListener('click', classify);
    $('input').addEventListener('input', function () {
      // typing means the loaded example no longer applies
      loadedExample = null;
      if ($('examples').value !== '') $('examples').value = '';
      setStatus('');
      updateCounter();
    });
    $('input').addEventListener('keydown', function (e) {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); classify(); }
    });
    $('copy').addEventListener('click', function () {
      var btn = $('copy');
      var done = function () { btn.textContent = 'Copied'; setTimeout(function () { btn.textContent = 'Copy reply'; }, 1200); };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(lastReply).then(done, function () { btn.textContent = 'Copy failed'; });
      } else {
        btn.textContent = 'Copy unavailable';
      }
    });

    // Start with a real held-out ticket so the page is never empty.
    if (spec.samples.length) {
      loadedExample = spec.samples[0];
      $('examples').value = '0';
      $('input').value = loadedExample.text;
      updateCounter();
      classify();
    }
  });
})();
