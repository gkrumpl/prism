/* PRISM project page: interactive results. Data comes from static/js/data.js
   (generated from the tables of the paper and its supplementary material). */
(function () {
  'use strict';

  var D = window.PRISM_DATA;
  var M = D ? D.methods : [];
  var OURS = M.indexOf('PRISM');
  var N = M.length;
  var CAL = {};
  var T1 = {};
  if (D) {
    D.oodCalibrated.forEach(function (n) { CAL[n] = true; });
    D.table1.cols.forEach(function (c, i) {
      T1[c] = D.table1.values.map(function (r) { return r[i]; });
    });
  }

  // ---------------------------------------------------------------- helpers

  function $(id) { return document.getElementById(id); }

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = text;
    return e;
  }

  function svg(tag, attrs, text) {
    var e = document.createElementNS('http://www.w3.org/2000/svg', tag);
    if (attrs) Object.keys(attrs).forEach(function (k) { e.setAttribute(k, attrs[k]); });
    if (text !== undefined) e.textContent = text;
    return e;
  }

  function name(i) { return i === OURS ? 'PRISM (ours)' : M[i] + (CAL[M[i]] ? '*' : ''); }
  function f2(v) { return v.toFixed(2); }
  function signed(v) { return (v > 0 ? '+' : v < 0 ? '−' : '±') + Math.abs(v).toFixed(2); }
  function ordinal(n) {
    var s = ['th', 'st', 'nd', 'rd'], v = n % 100;
    return n + (s[(v - 20) % 10] || s[v] || s[0]);
  }

  // rank 1 = best; ties share a rank
  function ranksOf(vals, higherIsBetter) {
    return vals.map(function (v) {
      var better = 0;
      for (var i = 0; i < vals.length; i++) {
        if (higherIsBetter ? vals[i] > v : vals[i] < v) better++;
      }
      return better + 1;
    });
  }

  // Chip row. groups: [{label, items: [{value, label, title, disabled}]}]
  function chips(host, groups, current, onPick) {
    var hadFocus = host.contains(document.activeElement);
    var pressed = null;
    host.replaceChildren();
    groups.forEach(function (g) {
      var wrap = el('span', 'chipgroup');
      if (g.label) wrap.appendChild(el('span', 'chipgroup-label', g.label));
      g.items.forEach(function (it) {
        var b = el('button', 'chip', it.label);
        b.type = 'button';
        var on = it.value === current;
        b.setAttribute('aria-pressed', String(on));
        if (on) pressed = b;
        if (it.title) b.title = it.title;
        if (it.disabled) b.disabled = true;
        b.addEventListener('click', function () { onPick(it.value); });
        wrap.appendChild(b);
      });
      host.appendChild(wrap);
    });
    if (hadFocus && pressed) pressed.focus({ preventScroll: true });
  }

  // One shared tooltip
  var tip = (function () {
    var box = null;
    function ensure() {
      if (!box) {
        box = el('div', 'tip');
        box.setAttribute('role', 'tooltip');
        document.body.appendChild(box);
      }
      return box;
    }
    function show(target, title, rows) {
      var b = ensure();
      b.replaceChildren();
      b.appendChild(el('div', 'tip-title', title));
      (rows || []).forEach(function (r) {
        var line = el('div', 'tip-row');
        line.appendChild(el('span', null, r[0]));
        line.appendChild(el('b', null, r[1]));
        b.appendChild(line);
      });
      b.style.display = 'block';
      var r = target.getBoundingClientRect();
      var bw = b.offsetWidth, bh = b.offsetHeight;
      var x = r.left + r.width / 2 - bw / 2;
      var y = r.top - bh - 8;
      if (y < 8) y = r.bottom + 8;
      x = Math.max(8, Math.min(x, document.documentElement.clientWidth - bw - 8));
      b.style.left = x + 'px';
      b.style.top = y + 'px';
    }
    function hide() { if (box) box.style.display = 'none'; }
    window.addEventListener('scroll', hide, { passive: true });
    return { show: show, hide: hide };
  })();

  function hover(node, fn) {
    node.addEventListener('mouseenter', function () { fn(node); });
    node.addEventListener('focus', function () { fn(node); });
    node.addEventListener('mouseleave', tip.hide);
    node.addEventListener('blur', tip.hide);
  }

  // ---------------------------------------------------------------- 1. explorer

  function initExplorer() {
    var chart = $('ex-chart');
    if (!chart || !D) return;
    var S = {};
    D.settings.forEach(function (s) { S[s.id] = s; });
    var TASKS = [
      { key: 'cifar10', label: 'CIFAR-10', bench: 'OpenOOD', ids: ['cifar10'] },
      { key: 'cifar100', label: 'CIFAR-100', bench: 'OpenOOD', ids: ['cifar100'] },
      { key: 'in1k', label: 'ImageNet-1k', bench: 'OpenOOD', ids: ['in1k_r50', 'in1k_swint', 'in1k_vitb'] },
      { key: 'midog', label: 'MIDOG', bench: 'OpenMIBOOD', ids: ['midog'] },
      { key: 'phakir', label: 'PhaKIR', bench: 'OpenMIBOOD', ids: ['phakir'] },
      { key: 'oasis3', label: 'OASIS-3', bench: 'OpenMIBOOD', ids: ['oasis3'] },
      { key: 'iconic', label: 'ICONIC-444', bench: 'ICONIC-444', ids: ['iconic_r18', 'iconic_cct', 'iconic_convnext'] }
    ];
    var BENCHES = ['OpenOOD', 'OpenMIBOOD', 'ICONIC-444'];
    var GROUP_LABEL = { mean: '', near: 'Near', far: 'Far', extreme: 'Extreme' };
    var ROW_H = 28;
    var st = { task: 'in1k', bb: 0, col: null, metric: 'auroc' };

    var rows = M.map(function (_, i) {
      var row = el('div', 'xrow' + (i === OURS ? ' ours' : ''));
      row.tabIndex = 0;
      var rk = el('span', 'rk');
      var nm = el('span', 'nm', name(i));
      var track = el('span', 'track');
      var fill = el('i', 'fill');
      track.appendChild(fill);
      var val = el('span', 'val');
      row.appendChild(rk); row.appendChild(nm); row.appendChild(track); row.appendChild(val);
      chart.appendChild(row);
      var o = { row: row, rk: rk, fill: fill, val: val, tipRows: [] };
      hover(row, function (n) { tip.show(n, name(i), o.tipRows); });
      return o;
    });
    chart.style.height = (N * ROW_H) + 'px';

    function task() { return TASKS.filter(function (t) { return t.key === st.task; })[0]; }

    function render() {
      var t = task();
      var s = S[t.ids[st.bb]];
      if (st.col === null || st.col >= s.cols.length) st.col = s.cols.length - 1;
      var col = s.cols[st.col];

      chips($('ex-task'), BENCHES.map(function (b) {
        return {
          label: b === 'ICONIC-444' ? '' : b,
          items: TASKS.filter(function (x) { return x.bench === b; })
            .map(function (x) { return { value: x.key, label: x.label }; })
        };
      }), st.task, function (v) { st.task = v; st.bb = 0; st.col = null; render(); });

      chips($('ex-backbone'), [{
        items: t.ids.map(function (id, i) { return { value: i, label: S[id].backbone }; })
      }], st.bb, function (v) { st.bb = v; render(); });

      chips($('ex-ood'), ['mean', 'near', 'far', 'extreme'].map(function (g) {
        return {
          label: GROUP_LABEL[g],
          items: s.cols.map(function (c, i) { return { value: i, label: c.label, group: c.group }; })
            .filter(function (c) { return c.group === g; })
        };
      }).filter(function (g) { return g.items.length; }), st.col, function (v) { st.col = v; render(); });

      chips($('ex-metric'), [{
        items: [
          { value: 'auroc', label: 'AUROC ↑', title: 'Area under the ROC curve; higher is better' },
          { value: 'fpr95', label: 'FPR95 ↓', title: 'False positive rate at 95% true positive rate; lower is better' }
        ]
      }], st.metric, function (v) { st.metric = v; render(); });

      var hi = st.metric === 'auroc';
      var vals = s[st.metric].map(function (r) { return r[st.col]; });
      var rank = ranksOf(vals, hi);
      var order = M.map(function (_, i) { return i; }).sort(function (a, b) {
        if (vals[a] === vals[b]) return (a === OURS ? -1 : b === OURS ? 1 : a - b);
        return hi ? vals[b] - vals[a] : vals[a] - vals[b];
      });
      order.forEach(function (mi, pos) {
        var r = rows[mi];
        r.row.style.transform = 'translateY(' + (pos * ROW_H) + 'px)';
        r.rk.textContent = rank[mi];
        r.fill.style.width = Math.max(0, Math.min(100, vals[mi])) + '%';
        r.val.textContent = f2(vals[mi]);
        r.tipRows = [
          ['AUROC', f2(s.auroc[mi][st.col]) + '%'],
          ['FPR95', f2(s.fpr95[mi][st.col]) + '%'],
          ['Rank (' + (hi ? 'AUROC' : 'FPR95') + ')', rank[mi] + ' of ' + N]
        ];
      });

      // summary sentence
      var sum = $('ex-summary');
      var p = vals[OURS], rk = rank[OURS];
      var tied = order.filter(function (i) { return i !== OURS && vals[i] === p; });
      sum.replaceChildren();
      var lead = el('span');
      lead.appendChild(el('b', null, 'PRISM: ' + f2(p) + '% ' + (hi ? 'AUROC' : 'FPR95')));
      lead.appendChild(document.createTextNode(' — ' + ordinal(rk) + ' of ' + N + ' methods' +
        (tied.length ? ' (tied with ' + (tied.length <= 3 ? tied.map(name).join(', ') : tied.length + ' others') + ')' : '') + '. '));
      sum.appendChild(lead);
      var others = order.filter(function (i) { return i !== OURS && vals[i] !== p; });
      if (others.length) {
        var o = others[0];
        sum.appendChild(document.createTextNode(
          (rk === 1 ? 'Next: ' : 'Best: ') + name(o) + ' (' + f2(vals[o]) + '%).'));
      }

      $('ex-note').textContent = (s.bench === s.task ? s.bench : s.bench + ' · ID: ' + s.task) + ' · ' + s.backbone + ' · OOD: ' + col.label +
        (col.group !== 'mean' && col.label.toLowerCase().indexOf(col.group) < 0 ? ' (' + col.group + '-OOD)' : '') + '. ' +
        (s.note ? s.note + ' ' : '') +
        (hi ? 'Higher is better.' : 'Lower is better.') +
        ' * MDSEns calibrates its layer weights on OOD data; interpret with caution.';
    }
    render();
  }

  // ---------------------------------------------------------------- 2. consistency matrix

  function initMatrix() {
    var table = $('matrix');
    if (!table || !D) return;
    var COLS = [
      ['c10', 'CIFAR-10', 'OpenOOD'], ['c100', 'CIFAR-100', 'OpenOOD'], ['in1k', 'ImageNet-1k', 'OpenOOD'],
      ['midog', 'MIDOG', 'OpenMIBOOD'], ['phakir', 'PhaKIR', 'OpenMIBOOD'], ['oasis', 'OASIS-3', 'OpenMIBOOD'],
      ['almond', 'Almond', 'ICONIC-444'], ['wheat', 'Wheat', 'ICONIC-444'], ['kernels', 'Kernels', 'ICONIC-444'], ['fg', 'Food-grade', 'ICONIC-444']
    ];
    var RK = {};
    COLS.forEach(function (c) { RK[c[0]] = ranksOf(T1[c[0]], true); });
    RK.avg = ranksOf(T1.avg, true);
    var st = { mode: 'auroc', key: 'avg', dir: -1 };

    function shade(t) {
      t = Math.max(0, Math.min(1, t));
      var a = [241, 245, 249], b = [30, 64, 175];
      var c = a.map(function (x, i) { return Math.round(x + (b[i] - x) * t); });
      return { bg: 'rgb(' + c.join(',') + ')', fg: t > 0.5 ? '#fff' : '#0f172a' };
    }
    function tAuroc(v) { var x = Math.max(0, (v - 40) / 60); return x * x; }
    function tRank(r) { return 1 - (r - 1) / (N - 1); }

    function sortVal(i) {
      if (st.key === 'name') return M[i].toLowerCase();
      return T1[st.key][i];
    }

    function headBtn(key, label, title) {
      var th = el('th', 'sortable');
      th.scope = 'col';
      if (st.key === key) th.setAttribute('aria-sort', st.dir < 0 ? 'descending' : 'ascending');
      var b = el('button', null, label);
      b.type = 'button';
      if (title) b.title = title;
      b.addEventListener('click', function () {
        if (st.key === key) st.dir = -st.dir;
        else { st.key = key; st.dir = key === 'name' ? 1 : -1; }
        render();
      });
      th.appendChild(b);
      return th;
    }

    function render() {
      chips($('mx-mode'), [{
        items: [{ value: 'auroc', label: 'AUROC' }, { value: 'rank', label: 'Rank' }]
      }], st.mode, function (v) { st.mode = v; render(); });

      var order = M.map(function (_, i) { return i; }).sort(function (a, b) {
        var x = sortVal(a), y = sortVal(b);
        if (x === y) return a - b;
        return (x < y ? -1 : 1) * st.dir;
      });

      var thead = el('thead');
      var r1 = el('tr', 'groups');
      var hm = headBtn('name', 'Method');
      hm.rowSpan = 2; hm.classList.add('method');
      r1.appendChild(hm);
      [['OpenOOD', 3, 'natural'], ['OpenMIBOOD', 3, 'medical'], ['ICONIC-444', 4, 'industrial']].forEach(function (g) {
        var th = el('th', 'group');
        th.colSpan = g[1]; th.scope = 'colgroup';
        th.appendChild(document.createTextNode(g[0] + ' '));
        th.appendChild(el('span', null, g[2]));
        r1.appendChild(th);
      });
      var ha = headBtn('avg', 'Average', 'Mean of the three benchmark means (Table 1 of the paper)');
      ha.rowSpan = 2; r1.appendChild(ha);
      var r2 = el('tr');
      COLS.forEach(function (c) { r2.appendChild(headBtn(c[0], c[1])); });
      thead.appendChild(r1); thead.appendChild(r2);

      var tbody = el('tbody');
      order.forEach(function (i) {
        var tr = el('tr', i === OURS ? 'ours' : null);
        var th = el('th', 'method', name(i));
        th.scope = 'row';
        tr.appendChild(th);
        COLS.forEach(function (c) {
          var v = T1[c[0]][i], rk = RK[c[0]][i];
          var sh = shade(st.mode === 'auroc' ? tAuroc(v) : tRank(rk));
          var td = el('td', 'cell', st.mode === 'auroc' ? v.toFixed(1) : String(rk));
          td.style.background = sh.bg; td.style.color = sh.fg;
          td.tabIndex = 0;
          hover(td, function (n) {
            tip.show(n, name(i) + ' · ' + c[1], [['AUROC', f2(v) + '%'], ['Rank', rk + ' of ' + N]]);
          });
          tr.appendChild(td);
        });
        var av = T1.avg[i];
        var sa = shade(st.mode === 'auroc' ? tAuroc(av) : tRank(RK.avg[i]));
        var ta = el('td', 'cell sum', st.mode === 'auroc' ? f2(av) : String(RK.avg[i]));
        ta.style.background = sa.bg; ta.style.color = sa.fg;
        tr.appendChild(ta);
        tbody.appendChild(tr);
      });
      table.replaceChildren(thead, tbody);

      // legend
      var lg = $('mx-legend');
      lg.replaceChildren();
      var stops = [];
      var ticks = st.mode === 'auroc' ? [40, 55, 70, 85, 100] : [N, 18, 12, 6, 1];
      for (var k = 0; k <= 10; k++) {
        var t = st.mode === 'auroc' ? tAuroc(40 + 6 * k) : k / 10;
        stops.push(shade(t).bg + ' ' + (k * 10) + '%');
      }
      lg.appendChild(el('span', 'lg-label', st.mode === 'auroc' ? 'AUROC (%)' : 'Rank'));
      var bar = el('span', 'lg-bar');
      bar.style.background = 'linear-gradient(to right,' + stops.join(',') + ')';
      var wrap = el('span', 'lg-scale');
      wrap.appendChild(bar);
      var tk = el('span', 'lg-ticks');
      ticks.forEach(function (v) { tk.appendChild(el('span', null, st.mode === 'auroc' && v === 40 ? '≤40' : String(v))); });
      wrap.appendChild(tk);
      lg.appendChild(wrap);
    }
    render();
  }

  // ---------------------------------------------------------------- 3. cross-domain scatter

  var AXES = [
    ['Benchmark means', [['openood', 'OpenOOD mean'], ['openmib', 'OpenMIBOOD mean'], ['iconic', 'ICONIC-444 mean']]],
    ['OpenOOD · natural', [['c10', 'CIFAR-10'], ['c100', 'CIFAR-100'], ['in1k', 'ImageNet-1k']]],
    ['OpenMIBOOD · medical', [['midog', 'MIDOG'], ['phakir', 'PhaKIR'], ['oasis', 'OASIS-3']]],
    ['ICONIC-444 · industrial', [['almond', 'Almond'], ['wheat', 'Wheat'], ['kernels', 'Kernels'], ['fg', 'Food-grade']]]
  ];
  var AXIS_LABEL = {};
  AXES.forEach(function (g) { g[1].forEach(function (o) { AXIS_LABEL[o[0]] = o[1]; }); });

  function fillAxisSelect(sel, value) {
    AXES.forEach(function (g) {
      var og = document.createElement('optgroup');
      og.label = g[0];
      g[1].forEach(function (o) {
        var op = document.createElement('option');
        op.value = o[0]; op.textContent = o[1];
        og.appendChild(op);
      });
      sel.appendChild(og);
    });
    sel.value = value;
  }

  function initScatter() {
    var host = $('scatter');
    if (!host || !D) return;
    var W = 520, H = 470, L = 54, R = 16, T = 14, B = 48;
    var LO = 20, HI = 100;
    function sx(v) { return L + (v - LO) / (HI - LO) * (W - L - R); }
    function sy(v) { return H - B - (v - LO) / (HI - LO) * (H - T - B); }
    var st = { x: 'in1k', y: 'openmib' };

    var root = svg('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': 'Scatter plot of AUROC per method on two selectable benchmarks' });
    var grid = svg('g', { class: 'sc-grid' });
    for (var v = LO; v <= HI; v += 20) {
      grid.appendChild(svg('line', { x1: sx(v), x2: sx(v), y1: sy(LO), y2: sy(HI) }));
      grid.appendChild(svg('line', { x1: sx(LO), x2: sx(HI), y1: sy(v), y2: sy(v) }));
      grid.appendChild(svg('text', { x: sx(v), y: sy(LO) + 16, 'text-anchor': 'middle' }, String(v)));
      grid.appendChild(svg('text', { x: sx(LO) - 8, y: sy(v) + 4, 'text-anchor': 'end' }, String(v)));
    }
    root.appendChild(grid);
    root.appendChild(svg('line', { class: 'sc-diag', x1: sx(LO), y1: sy(LO), x2: sx(HI), y2: sy(HI) }));
    var xl = svg('text', { class: 'sc-axis', x: (L + W - R) / 2, y: H - 8, 'text-anchor': 'middle' });
    var yl = svg('text', { class: 'sc-axis', x: 0, y: 0, 'text-anchor': 'middle', transform: 'translate(14,' + ((T + H - B) / 2) + ') rotate(-90)' });
    root.appendChild(xl); root.appendChild(yl);

    var layer = svg('g');
    root.appendChild(layer);
    var order = M.map(function (_, i) { return i; }).filter(function (i) { return i !== OURS; }).concat([OURS]);
    var pts = {};
    order.forEach(function (i) {
      var g = svg('g', { class: 'pt' + (i === OURS ? ' ours' : ''), tabindex: '0' });
      g.appendChild(svg('circle', { r: i === OURS ? 8 : 5.5 }));
      layer.appendChild(g);
      pts[i] = g;
      hover(g, function (n) {
        tip.show(n, name(i), [[AXIS_LABEL[st.x], f2(T1[st.x][i]) + '%'], [AXIS_LABEL[st.y], f2(T1[st.y][i]) + '%']]);
      });
    });
    host.appendChild(root);

    var selX = $('sc-x'), selY = $('sc-y');
    fillAxisSelect(selX, st.x); fillAxisSelect(selY, st.y);
    selX.addEventListener('change', function () { st.x = selX.value; render(); });
    selY.addEventListener('change', function () { st.y = selY.value; render(); });
    var PRESETS = [
      ['Natural × medical', 'in1k', 'openmib'],
      ['Natural × industrial', 'openood', 'iconic'],
      ['Medical × industrial', 'openmib', 'iconic']
    ];

    function render() {
      selX.value = st.x; selY.value = st.y;
      var cur = -1;
      PRESETS.forEach(function (p, i) { if (p[1] === st.x && p[2] === st.y) cur = i; });
      chips($('sc-presets'), [{ items: PRESETS.map(function (p, i) { return { value: i, label: p[0] }; }) }], cur,
        function (v) { st.x = PRESETS[v][1]; st.y = PRESETS[v][2]; render(); });

      var X = T1[st.x], Y = T1[st.y];
      xl.textContent = 'AUROC on ' + AXIS_LABEL[st.x] + ' (%)';
      yl.textContent = 'AUROC on ' + AXIS_LABEL[st.y] + ' (%)';
      order.forEach(function (i) {
        pts[i].style.transform = 'translate(' + sx(X[i]).toFixed(1) + 'px,' + sy(Y[i]).toFixed(1) + 'px)';
        pts[i].setAttribute('aria-label', name(i) + ': ' + f2(X[i]) + '% on ' + AXIS_LABEL[st.x] + ', ' + f2(Y[i]) + '% on ' + AXIS_LABEL[st.y]);
      });

      var ax = 0, ay = 0, both = 0;
      for (var i = 0; i < N; i++) {
        if (i === OURS) continue;
        var bx = X[i] > X[OURS], by = Y[i] > Y[OURS];
        if (bx) ax++; if (by) ay++; if (bx && by) both++;
      }
      $('sc-summary').textContent =
        (ax ? ax + ' of ' + (N - 1) + ' other methods score higher than PRISM on ' + AXIS_LABEL[st.x] : 'No other method scores higher than PRISM on ' + AXIS_LABEL[st.x]) + ', ' +
        (ay ? ay : 'none') + ' on ' + AXIS_LABEL[st.y] + (ax || ay ? ', ' + (both ? both : 'none') + ' on both.' : '.');
    }
    render();
  }

  // ---------------------------------------------------------------- 4. head-to-head

  function initDuel() {
    var host = $('duel');
    if (!host || !D) return;
    var sel = $('duel-method');
    M.forEach(function (m, i) {
      if (i === OURS) return;
      var op = document.createElement('option');
      op.value = String(i); op.textContent = name(i);
      sel.appendChild(op);
    });
    var st = { other: M.indexOf('MDS++') };
    sel.value = String(st.other);
    sel.addEventListener('change', function () { st.other = +sel.value; render(); });

    var ROWS = [
      ['OpenOOD', [['c10', 'CIFAR-10'], ['c100', 'CIFAR-100'], ['in1k', 'ImageNet-1k']]],
      ['OpenMIBOOD', [['midog', 'MIDOG'], ['phakir', 'PhaKIR'], ['oasis', 'OASIS-3']]],
      ['ICONIC-444', [['almond', 'Almond'], ['wheat', 'Wheat'], ['kernels', 'Kernels'], ['fg', 'Food-grade']]],
      ['Means', [['openood', 'OpenOOD'], ['openmib', 'OpenMIBOOD'], ['iconic', 'ICONIC-444'], ['avg', 'Average']]]
    ];
    var LO = 20, HI = 100;
    function pos(v) { return (Math.max(LO, Math.min(HI, v)) - LO) / (HI - LO) * 100; }
    var items = [];
    ROWS.forEach(function (g) {
      host.appendChild(el('div', 'duel-group', g[0]));
      g[1].forEach(function (r) {
        var row = el('div', 'duel-row' + (g[0] === 'Means' ? ' is-mean' : ''));
        row.tabIndex = 0;
        row.appendChild(el('span', 'lbl', r[1]));
        var track = el('span', 'duel-track');
        var link = el('i', 'link');
        var a = el('i', 'dot other');
        var b = el('i', 'dot ours');
        track.appendChild(link); track.appendChild(a); track.appendChild(b);
        row.appendChild(track);
        var delta = el('span', 'delta');
        row.appendChild(delta);
        host.appendChild(row);
        var it = { key: r[0], label: r[1], link: link, a: a, b: b, delta: delta, row: row, isMean: g[0] === 'Means' };
        hover(row, function (n) {
          tip.show(n, it.label, [['PRISM', f2(T1[it.key][OURS]) + '%'], [name(st.other), f2(T1[it.key][st.other]) + '%'], ['Difference', signed(T1[it.key][OURS] - T1[it.key][st.other])]]);
        });
        items.push(it);
      });
    });
    var axis = el('div', 'duel-row duel-axis');
    axis.appendChild(el('span', 'lbl'));
    var ticks = el('span', 'duel-track ticks');
    [20, 40, 60, 80, 100].forEach(function (v) {
      var s = el('span', null, String(v));
      s.style.left = pos(v) + '%';
      ticks.appendChild(s);
    });
    axis.appendChild(ticks);
    axis.appendChild(el('span', 'delta', 'Δ'));
    host.appendChild(axis);

    function render() {
      var wins = 0, total = 0;
      items.forEach(function (it) {
        var p = T1[it.key][OURS], o = T1[it.key][st.other], d = p - o;
        it.a.style.left = pos(o) + '%';
        it.b.style.left = pos(p) + '%';
        it.link.style.left = Math.min(pos(o), pos(p)) + '%';
        it.link.style.width = Math.abs(pos(p) - pos(o)) + '%';
        it.row.classList.toggle('ahead', d > 0);
        it.row.classList.toggle('behind', d < 0);
        it.delta.textContent = signed(d);
        if (!it.isMean) { total++; if (d > 0) wins++; }
      });
      var d = T1.avg[OURS] - T1.avg[st.other];
      $('duel-name').textContent = name(st.other);
      $('duel-summary').textContent = 'PRISM is ahead of ' + name(st.other) + ' on ' + wins + ' of ' + total +
        ' ID tasks; ' + signed(d) + ' AUROC points on the overall average.';
    }
    render();
  }

  // ---------------------------------------------------------------- misc

  function initVideo() {
    var btn = $('video-facade');
    if (!btn) return;
    btn.addEventListener('click', function () {
      var f = document.createElement('iframe');
      f.src = 'https://www.youtube-nocookie.com/embed/' + btn.dataset.yt + '?autoplay=1&rel=0';
      f.title = 'PRISM: Unified Multi-Layer Subspace Modeling for Cross-Domain OOD Detection (video)';
      f.allow = 'accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture';
      f.allowFullscreen = true;
      f.setAttribute('referrerpolicy', 'strict-origin-when-cross-origin');
      btn.parentNode.replaceChild(f, btn);
    });
  }

  function initCopy() {
    var btn = $('copy-bibtex');
    var code = $('bibtex-code');
    if (!btn || !code) return;
    var label = btn.querySelector('.copy-text');
    btn.addEventListener('click', function () {
      var text = code.textContent.trim() + '\n';
      var done = function () {
        btn.classList.add('copied');
        label.textContent = 'Copied';
        setTimeout(function () { btn.classList.remove('copied'); label.textContent = 'Copy'; }, 1800);
      };
      var fallback = function () {
        var ta = document.createElement('textarea');
        ta.value = text;
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        try { document.execCommand('copy'); done(); } catch (e) { /* ignore */ }
        document.body.removeChild(ta);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(done, fallback);
      } else {
        fallback();
      }
    });
  }

  function initLightbox() {
    var dlg = $('lightbox');
    if (!dlg || typeof dlg.showModal !== 'function') return;
    var big = dlg.querySelector('img');
    document.querySelectorAll('img.zoomable').forEach(function (img) {
      img.tabIndex = 0;
      img.setAttribute('role', 'button');
      var open = function () {
        big.src = img.currentSrc || img.src;
        big.alt = img.alt;
        dlg.showModal();
      };
      img.addEventListener('click', open);
      img.addEventListener('keydown', function (e) {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(); }
      });
    });
    dlg.addEventListener('click', function () { dlg.close(); });
  }

  document.addEventListener('DOMContentLoaded', function () {
    [initExplorer, initMatrix, initScatter, initDuel, initVideo, initCopy, initLightbox].forEach(function (fn) {
      try { fn(); } catch (e) { if (window.console) console.error(e); }
    });
  });
})();
