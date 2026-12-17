'use strict';
/* Polymarket CNN viewer: pick a market, show its price history up to the cut the model sees,
   then branch into the actual (hidden) path and the CNN's forecast, computed in the browser. */

const ORT_VERSION = '1.20.1';
const ROW_H = 58;

const state = {
  markets: [],      // [{id, title, event, eventSlug, nDays, volume, label, closed, split, hay}]
  filtered: [],
  selected: null,   // market object
  series: null,     // parsed CSV for the selected market
  cut: null,        // current cut fraction
  model: null,      // {session, info} or null
  split: new Map(), // id -> 'train' | 'val'
};
const charts = { price: null, vol: null };
const $ = id => document.getElementById(id);

/* ---------- formatting ---------- */
const pct = p => (p == null || Number.isNaN(p)) ? '–' : `${(p * 100).toFixed(1)}%`;
const usd = v => v == null ? '–' : v >= 1e6 ? `$${(v / 1e6).toFixed(1)}M` : v >= 1e3 ? `$${(v / 1e3).toFixed(0)}k` : `$${Math.round(v)}`;
const outcomeName = l => l === 1 ? 'YES' : l === 0 ? 'NO' : l === 0.5 ? '50/50' : 'Unresolved';
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const esc = s => s.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

/* ---------- loading ---------- */
async function fetchJSON(url, optional = false) {
  const r = await fetch(url);
  if (!r.ok) {
    if (optional) return null;
    throw new Error(`${url}: HTTP ${r.status}`);
  }
  return r.json();
}

async function loadModel() {
  const info = await fetchJSON('model/model.json', true);
  if (!info) return null;
  ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
  ort.env.wasm.numThreads = 1;  // GitHub Pages can't send the cross-origin-isolation headers threads need
  const session = await ort.InferenceSession.create('model/model.onnx', { executionProviders: ['wasm'] });
  return { session, info };
}

async function init() {
  const [index, model, split] = await Promise.all([
    fetchJSON('data/markets.json'),
    loadModel().catch(e => { console.error(e); return null; }),
    fetchJSON('model/split.json', true),
  ]);
  state.model = model;
  if (split) {
    for (const id of split.train || []) state.split.set(id, 'train');
    for (const id of split.val || []) state.split.set(id, 'val');
  }
  const f = Object.fromEntries(index.fields.map((k, i) => [k, i]));
  state.markets = index.markets.map(r => {
    const [evTitle, evSlug] = index.events[r[f.event]];
    const m = {
      id: r[f.id], title: r[f.title], event: evTitle, eventSlug: evSlug,
      nDays: r[f.n_days], volume: r[f.volume_usd], label: r[f.label], closed: r[f.closed],
      split: state.split.get(r[f.id]) || null,
    };
    m.hay = `${m.title} ${m.event} ${m.id}`.toLowerCase();
    return m;
  });
  renderModelInfo();
  applyFilters();
  const fromHash = decodeURIComponent(location.hash.slice(1));
  const start = state.markets.find(m => m.id === fromHash);
  if (start) select(start, true);
}

function renderModelInfo() {
  const el = $('model-info');
  const info = state.model?.info;
  if (!info) {
    el.innerHTML = 'No model loaded: put <code>model.onnx</code>, <code>model.json</code> and <code>split.json</code> ' +
      'from the notebook\'s export cell into <code>model/</code>. Price history still works.';
    return;
  }
  const bits = [
    `Model run "${esc(String(info.run_name))}", epoch ${info.best_epoch}`,
    `validation accuracy ${pct(info.val_acc)}`,
    info.val_bal_acc != null ? `balanced ${pct(info.val_bal_acc)}` : null,
    `window ${info.window} days, trained with the last ${Math.round(info.cut_frac * 100)}% of each market hidden`,
    `exported ${esc(String(info.exported_at || '').slice(0, 10))}`,
  ].filter(Boolean);
  el.textContent = '';
  el.innerHTML = bits.join(' · ') +
    '. Markets marked "train" were seen during training, so their predictions are optimistic.';
}

/* ---------- sidebar ---------- */
let searchTimer = null;
function applyFilters() {
  const q = $('search').value.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const fs = $('f-split').value, fo = $('f-outcome').value, sort = $('f-sort').value;
  let out = state.markets.filter(m =>
    (fs === 'all' || m.split === fs) &&
    (fo === 'all' || m.label === Number(fo)) &&
    q.every(w => m.hay.includes(w)));
  if (sort === 'days') out = out.slice().sort((a, b) => (b.nDays || 0) - (a.nDays || 0));
  else if (sort === 'closed') out = out.slice().sort((a, b) => (b.closed || '').localeCompare(a.closed || ''));
  state.filtered = out;  // markets.json is already sorted by volume
  $('count').textContent = `${out.length.toLocaleString()} of ${state.markets.length.toLocaleString()} markets` +
    (fs !== 'all' && !state.split.size ? ' (no split.json loaded)' : '');
  $('list-inner').style.height = `${out.length * ROW_H}px`;
  $('list').scrollTop = 0;
  renderRows();
}

function renderRows() {
  const list = $('list'), inner = $('list-inner');
  const first = Math.max(0, Math.floor(list.scrollTop / ROW_H) - 5);
  const last = Math.min(state.filtered.length, first + Math.ceil(list.clientHeight / ROW_H) + 10);
  const html = [];
  for (let i = first; i < last; i++) {
    const m = state.filtered[i];
    const cls = m.label === 1 ? 'yes' : m.label === 0 ? 'no' : '';
    html.push(
      `<div class="row${state.selected === m ? ' sel' : ''}" data-i="${i}" style="top:${i * ROW_H}px">` +
      `<div class="t" title="${esc(m.title)}">${esc(m.title)}</div>` +
      `<div class="m"><span class="tag ${cls}">${outcomeName(m.label)}</span>` +
      (m.split ? `<span class="tag">${m.split}</span>` : '') +
      `${usd(m.volume)} · ${m.nDays} d · ${esc(m.event || '')}</div></div>`);
  }
  inner.innerHTML = html.join('');
}

/* ---------- series ---------- */
async function loadSeries(id) {
  const r = await fetch(`data/series/${id}.csv`);
  if (!r.ok) throw new Error(`series ${id}: HTTP ${r.status}`);
  const lines = (await r.text()).trim().split(/\r?\n/);
  const head = lines[0].split(',');
  const col = name => head.indexOf(name);
  const idx = ['close', 'high', 'low', 'volume', 'shares_traded'].map(col);
  const dates = [], rows = [];
  for (const line of lines.slice(1)) {
    const c = line.split(',');
    dates.push(c[col('date')]);
    rows.push(idx.map(j => (c[j] === '' || c[j] == null) ? NaN : Number(c[j])));
  }
  return { dates, rows };
}

/* Same preprocessing as the notebook (cells 3-4):
   prices ffill then bfill over the full series, volumes NaN -> 0, keep floor(n * (1 - cut)) days,
   take the last `window` of them, log1p the two volume columns, left-pad (prices repeat the first
   visible value, volumes 0), and lay out as [features, window]. */
function filledRows(rows) {
  const out = rows.map(r => r.slice());
  for (let j = 0; j < 3; j++) {
    let prev = NaN;
    for (const r of out) { if (Number.isNaN(r[j])) r[j] = prev; else prev = r[j]; }
    let next = NaN;
    for (let i = out.length - 1; i >= 0; i--) { if (Number.isNaN(out[i][j])) out[i][j] = next; else next = out[i][j]; }
  }
  for (const r of out) for (let j = 3; j < 5; j++) if (Number.isNaN(r[j])) r[j] = 0;
  return out;
}

function keepDays(n, cut) { return Math.floor(n * (1 - cut)); }

function makeInput(filled, keep, window) {
  const a = filled.slice(0, keep).slice(-window);
  const x = new Float32Array(5 * window);
  const pad = window - a.length;
  for (let t = 0; t < window; t++) {
    const r = t < pad ? null : a[t - pad];
    for (let j = 0; j < 5; j++) {
      let v;
      if (r) v = j >= 3 ? Math.log1p(r[j]) : r[j];
      else v = j >= 3 ? 0 : a[0][j];
      x[j * window + t] = v;
    }
  }
  return x;
}

async function predict(filled, keep) {
  const { session, info } = state.model;
  const x = makeInput(filled, keep, info.window);
  const out = await session.run({ x: new ort.Tensor('float32', x, [1, 5, info.window]) });
  const logit = out[session.outputNames[0]].data[0];
  return 1 / (1 + Math.exp(-logit));
}

/* ---------- selection & rendering ---------- */
let selectToken = 0;
async function select(m, scrollIntoView = false) {
  state.selected = m;
  history.replaceState(null, '', `#${m.id}`);
  renderRows();
  if (scrollIntoView) {
    const i = state.filtered.indexOf(m);
    if (i >= 0) $('list').scrollTop = Math.max(0, i * ROW_H - 100);
  }
  $('m-title').textContent = m.title;
  $('m-event').textContent = m.event || '';
  const link = m.eventSlug ? ` · <a href="https://polymarket.com/event/${encodeURIComponent(m.eventSlug)}" target="_blank" rel="noopener">Polymarket ↗</a>` : '';
  $('m-meta').innerHTML = `${usd(m.volume)} volume · ${m.nDays} days · closed ${esc(m.closed || '?')}${link}`;

  const token = ++selectToken;
  let series;
  try {
    series = await loadSeries(m.id);
  } catch (e) {
    $('m-meta').textContent += ` · failed to load history (${e.message})`;
    return;
  }
  if (token !== selectToken) return;  // a newer selection won
  series.filled = filledRows(series.rows);
  state.series = series;
  if (state.cut == null) state.cut = state.model?.info.cut_frac ?? 0.2;
  $('cut').value = state.cut;
  await render();
}

async function render() {
  const m = state.selected, s = state.series;
  if (!m || !s) return;
  const token = selectToken;
  const n = s.dates.length;
  const keep = keepDays(n, state.cut);
  const info = state.model?.info;
  $('cut-val').textContent = `${Math.round(state.cut * 100)}% (${n - keep} of ${n} days)`;
  $('controls').hidden = $('cards').hidden = $('table-view').hidden = false;
  $('empty').hidden = true;

  let p = null, predNote = '';
  if (keep < 1) predNote = 'nothing left to predict from';
  else if (!state.model) predNote = 'no model loaded';
  else {
    p = await predict(s.filled, keep);
    if (token !== selectToken) return;
    if (keep < info.min_days) predNote = `only ${keep} visible days (training used ≥ ${info.min_days})`;
  }

  // cards
  const predCls = p == null ? '' : p > 0.5 ? 'yes' : 'no';
  $('c-pred').className = `v ${predCls}`;
  $('c-pred').textContent = p == null ? '–' : p > 0.5 ? 'YES' : 'NO';
  const correct = p != null && (m.label === 0 || m.label === 1) ? ((p > 0.5) === (m.label === 1)) : null;
  $('c-prob').textContent = p == null ? predNote :
    `P(YES) ${pct(p)}` + (correct == null ? '' : correct ? ' · correct' : ' · wrong') + (predNote ? ` · ${predNote}` : '');
  $('c-actual').className = `v ${m.label === 1 ? 'yes' : m.label === 0 ? 'no' : ''}`;
  $('c-actual').textContent = outcomeName(m.label);
  $('c-actual-s').textContent = m.closed ? `closed ${m.closed}` : '';
  const lastClose = keep >= 1 ? s.filled[keep - 1][0] : null;
  $('c-last').textContent = pct(lastClose);
  $('c-last-s').textContent = keep >= 1 ? `${s.dates[keep - 1]} · baseline says ${lastClose > 0.5 ? 'YES' : 'NO'}` : '';
  $('c-split').textContent = m.split ? (m.split === 'val' ? 'Validation' : 'Training') : '–';
  $('c-split-s').textContent = m.split === 'train' ? 'seen during training' : m.split === 'val' ? 'never trained on' :
    state.split.size ? 'not used (too short or unlabeled)' : 'no split.json loaded';

  drawCharts(m, s, keep, p);
  renderTable(s, keep);
}

/* Shaded band + divider over the hidden part of the series */
const hiddenBand = {
  id: 'hiddenBand',
  beforeDatasetsDraw(chart, _args, opts) {
    if (opts.from == null || opts.from >= chart.data.labels.length) return;
    const { ctx, chartArea: a, scales: { x } } = chart;
    const step = chart.data.labels.length > 1 ? x.getPixelForValue(1) - x.getPixelForValue(0) : 0;
    const x0 = opts.from > 0 ? x.getPixelForValue(opts.from - 1) + step / 2 : a.left;
    ctx.save();
    ctx.fillStyle = css('--hidden-band');
    ctx.fillRect(x0, a.top, a.right - x0, a.bottom - a.top);
    if (opts.label) {
      ctx.strokeStyle = css('--text-secondary');
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(x0, a.top); ctx.lineTo(x0, a.bottom); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = css('--text-secondary');
      ctx.font = '12px system-ui, sans-serif';
      ctx.fillText(opts.label, x0 + 6, a.top + 14);
    }
    ctx.restore();
  },
};

function drawCharts(m, s, keep, p) {
  const n = s.dates.length;
  const close = s.filled.map(r => r[0]);
  const accent = css('--accent'), predicted = css('--predicted');
  const text = css('--text-primary'), text2 = css('--text-secondary'), grid = css('--grid');
  const seen = close.map((v, i) => i < keep ? v : null);
  const actual = close.map((v, i) => i >= keep - 1 && keep >= 1 ? v : null);
  const resolved = (m.label === 0 || m.label === 1 || m.label === 0.5) ? m.label : null;
  const outcome = close.map((_, i) => i === n - 1 ? resolved : null);
  const forecast = close.map((_, i) => p == null ? null : i === keep - 1 ? close[keep - 1] : i === n - 1 ? p : null);

  const datasets = [
    { label: 'Price seen by model', data: seen, borderColor: text, backgroundColor: text, borderWidth: 2, pointRadius: 0, tension: 0 },
    { label: 'Actual price (hidden)', data: actual, borderColor: accent, backgroundColor: accent, borderWidth: 2, pointRadius: 0, tension: 0 },
    { label: `Resolved ${outcomeName(resolved)}`, data: outcome, borderColor: css('--surface-1'), backgroundColor: accent,
      pointRadius: 6, pointHoverRadius: 8, borderWidth: 2, showLine: false },
    { label: p == null ? 'CNN forecast (none)' : `CNN forecast P(YES) ${pct(p)}`, data: forecast, borderColor: predicted,
      backgroundColor: predicted, borderWidth: 2, borderDash: [6, 4], spanGaps: true, tension: 0,
      pointRadius: forecast.map((v, i) => i === n - 1 && v != null ? 7 : 0), pointStyle: 'triangle', pointHoverRadius: 8 },
  ];
  const pctTick = v => `${Math.round(v * 100)}%`;
  const baseX = { ticks: { color: text2, maxTicksLimit: 8, maxRotation: 0 }, grid: { display: false }, border: { color: grid } };
  const hiddenOpts = { from: keep, label: keep < n ? `hidden from model (${n - keep} d)` : null };

  if (!charts.price) {
    charts.price = new Chart($('price-chart'), {
      type: 'line',
      data: { labels: s.dates, datasets },
      plugins: [hiddenBand],
      options: {
        animation: false, maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
        scales: {
          x: baseX,
          y: { min: 0, max: 1, ticks: { color: text2, callback: pctTick, stepSize: 0.25 }, grid: { color: grid }, border: { display: false } },
        },
        plugins: {
          hiddenBand: hiddenOpts,
          legend: { labels: { color: text, usePointStyle: true, boxHeight: 6 } },
          tooltip: {
            filter: item => item.raw != null,
            callbacks: { label: c => `${c.dataset.label.split(' P(')[0]}: ${pct(c.raw)}` },
          },
        },
      },
    });
  } else {
    charts.price.data.labels = s.dates;
    charts.price.data.datasets = datasets;
    charts.price.options.plugins.hiddenBand = hiddenOpts;
    charts.price.update();
  }

  const vol = s.rows.map(r => Number.isNaN(r[3]) ? 0 : r[3]);
  const volColors = vol.map((_, i) => i < keep ? text2 : accent);
  if (!charts.vol) {
    charts.vol = new Chart($('vol-chart'), {
      type: 'bar',
      data: { labels: s.dates, datasets: [{ label: 'Volume', data: vol, backgroundColor: volColors, borderRadius: 2, barPercentage: 0.9, categoryPercentage: 1 }] },
      plugins: [hiddenBand],
      options: {
        animation: false, maintainAspectRatio: false,
        scales: {
          x: { ...baseX, ticks: { display: false } },
          y: { ticks: { color: text2, maxTicksLimit: 3, callback: v => usd(v) }, grid: { color: grid }, border: { display: false } },
        },
        plugins: { hiddenBand: { from: keep }, legend: { display: false },
          tooltip: { callbacks: { label: c => `Volume ${usd(c.raw)}` } } },
      },
    });
  } else {
    charts.vol.data.labels = s.dates;
    charts.vol.data.datasets[0].data = vol;
    charts.vol.data.datasets[0].backgroundColor = volColors;
    charts.vol.options.plugins.hiddenBand = { from: keep };
    charts.vol.update();
  }
}

function renderTable(s, keep) {
  const f = v => Number.isNaN(v) ? '' : v.toFixed(3);
  const g = v => Number.isNaN(v) ? '' : Math.round(v).toLocaleString();
  $('tbody').innerHTML = s.dates.map((d, i) => {
    const r = s.rows[i];
    return `<tr class="${i >= keep ? 'hidden-row' : ''}"><td>${d}</td><td>${f(r[0])}</td><td>${f(r[1])}</td><td>${f(r[2])}</td>` +
      `<td>${g(r[3])}</td><td>${g(r[4])}</td><td>${i < keep ? 'yes' : 'no'}</td></tr>`;
  }).join('');
}

/* ---------- events ---------- */
$('search').addEventListener('input', () => { clearTimeout(searchTimer); searchTimer = setTimeout(applyFilters, 120); });
for (const id of ['f-split', 'f-outcome', 'f-sort']) $(id).addEventListener('change', applyFilters);
$('list').addEventListener('scroll', () => requestAnimationFrame(renderRows));
window.addEventListener('resize', renderRows);
$('list-inner').addEventListener('click', e => {
  const row = e.target.closest('.row');
  if (row) select(state.filtered[Number(row.dataset.i)]);
});
$('list').addEventListener('keydown', e => {
  if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
  e.preventDefault();
  const i = state.filtered.indexOf(state.selected) + (e.key === 'ArrowDown' ? 1 : -1);
  if (i >= 0 && i < state.filtered.length) select(state.filtered[i], true);
});
$('cut').addEventListener('input', () => { state.cut = Number($('cut').value); render(); });
$('cut-reset').addEventListener('click', () => {
  state.cut = state.model?.info.cut_frac ?? 0.2;
  $('cut').value = state.cut;
  render();
});
window.addEventListener('hashchange', () => {
  const m = state.markets.find(x => x.id === decodeURIComponent(location.hash.slice(1)));
  if (m && m !== state.selected) select(m, true);
});

init().catch(e => { $('count').textContent = `Failed to load: ${e.message}`; console.error(e); });
