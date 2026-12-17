'use strict';
/* Polymarket CNN viewer: pick a market (from the dataset, or any Polymarket URL), show its price
   history up to the cut the model sees, then branch into the actual (hidden) path and the CNN's
   forecast, computed in the browser. */

const ORT_VERSION = '1.20.1';
const ROW_H = 58;
const GAMMA = 'https://gamma-api.polymarket.com';
const DATA_API = 'https://data-api.polymarket.com';
const SETTLE = 120;            // seconds: skip the newest 2 minutes of an open market (as build_daily.py)
const FUTURE_DAYS_MAX = 120;   // open markets: chart this many days ahead at most, then jump to the end date

const state = {
  markets: [],      // dataset: [{id, title, event, eventSlug, nDays, volume, label, closed, split, hay}]
  byId: new Map(),
  filtered: [],
  view: null,       // {m, series, live?}: what is on screen
  cut: null,        // current cut fraction
  model: null,      // {session, info} or null
  split: new Map(), // id -> 'train' | 'val'
  urlMarkets: [],   // markets found for the pasted URL
};
const charts = { price: null, vol: null };
const $ = id => document.getElementById(id);

/* ---------- formatting ---------- */
const pct = p => (p == null || Number.isNaN(p)) ? '–' : `${(p * 100).toFixed(1)}%`;
const usd = v => v == null ? '–' : v >= 1e6 ? `$${(v / 1e6).toFixed(1)}M` : v >= 1e3 ? `$${(v / 1e3).toFixed(0)}k` : `$${Math.round(v)}`;
const outcomeName = l => l === 1 ? 'YES' : l === 0 ? 'NO' : l === 0.5 ? '50/50' : 'Unresolved';
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const dayOf = ts => new Date(ts * 1000).toISOString().slice(0, 10);          // epoch s -> 'YYYY-MM-DD' (UTC)
const dayStart = d => Date.parse(`${d}T00:00:00Z`) / 1000;                   // 'YYYY-MM-DD' -> epoch s
const addDays = (d, k) => dayOf(dayStart(d) + k * 86400);
function parseDt(s) {   // ISO or Postgres-style '2026-01-01 09:26:37+00' -> epoch s
  if (!s) return null;
  let t = String(s).trim().replace(' ', 'T');
  if (/[+-]\d\d$/.test(t)) t += ':00';
  const ms = Date.parse(t);
  return Number.isNaN(ms) ? null : ms / 1000;
}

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
  for (const m of state.markets) state.byId.set(m.id, m);
  renderModelInfo();
  applyFilters();
  await fromHash();
}

async function fromHash() {
  const h = decodeURIComponent(location.hash.slice(1));
  if (h.startsWith('live=')) {
    $('url').value = h.slice(5);
    await lookupUrl(h.slice(5));
  } else if (state.byId.has(h) && state.view?.m.id !== h) {
    selectDataset(state.byId.get(h), true);
  }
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
    `Model run "${esc(info.run_name)}", epoch ${info.best_epoch}`,
    `validation accuracy ${pct(info.val_acc)}`,
    info.val_bal_acc != null ? `balanced ${pct(info.val_bal_acc)}` : null,
    `window ${info.window} days, trained with the last ${Math.round(info.cut_frac * 100)}% of each market hidden`,
    `exported ${esc(String(info.exported_at || '').slice(0, 10))}`,
  ].filter(Boolean);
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
      `<div class="row${state.view?.m === m ? ' sel' : ''}" data-i="${i}" style="top:${i * ROW_H}px">` +
      `<div class="t" title="${esc(m.title)}">${esc(m.title)}</div>` +
      `<div class="m"><span class="tag ${cls}">${outcomeName(m.label)}</span>` +
      (m.split ? `<span class="tag">${m.split}</span>` : '') +
      `${usd(m.volume)} · ${m.nDays} d · ${esc(m.event || '')}</div></div>`);
  }
  inner.innerHTML = html.join('');
}

/* ---------- dataset series ---------- */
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

/* ---------- live markets (any Polymarket URL) ----------
   Builds the same daily rows as scripts/build_daily.py: closes from 1-day midpoint buckets, high/low
   from 12-hour buckets, volume and shares from taker trades. Trades come newest first, so only as
   many pages are fetched as the model's window needs; older days show no volume. */
function parsePolymarketInput(text) {
  const t = text.trim();
  if (/^0x[0-9a-f]{64}$/i.test(t)) return { conditionId: t.toLowerCase() };
  let u;
  try { u = new URL(t.includes('://') ? t : `https://${t}`); } catch { return null; }
  if (!/(^|\.)polymarket\.com$/.test(u.hostname)) return null;
  const parts = u.pathname.split('/').filter(Boolean);
  const i = parts.findIndex(p => p === 'event' || p === 'market');
  if (i < 0 || !parts[i + 1]) return null;
  return parts[i] === 'event'
    ? { eventSlug: parts[i + 1], marketSlug: parts[i + 2] || null }
    : { marketSlug: parts[i + 1] };
}

async function gamma(path, params) {
  const q = new URLSearchParams(params);
  const r = await fetch(`${GAMMA}${path}?${q}`);
  if (!r.ok) throw new Error(`Polymarket lookup failed (HTTP ${r.status})`);
  return r.json();
}

async function findMarkets(p) {
  let markets = [], event = null;
  if (p.conditionId) {
    for (const closed of ['false', 'true']) markets.push(...await gamma('/markets', { condition_ids: p.conditionId, closed }));
  } else if (p.eventSlug) {
    const evs = await gamma('/events', { slug: p.eventSlug });
    event = evs[0] || null;
    markets = event?.markets || [];
  }
  if (!markets.length && p.marketSlug) {
    markets = await gamma('/markets', { slug: p.marketSlug });
  }
  markets = markets.filter(m => m.conditionId && m.clobTokenIds);
  for (const m of markets) {
    m._event = event || m.events?.[0] || null;
    m._preferred = p.marketSlug && m.slug === p.marketSlug;
  }
  return markets.sort((a, b) => (b._preferred - a._preferred) || (Number(b.volumeNum) || 0) - (Number(a.volumeNum) || 0));
}

async function fetchBuckets(token, bucket) {
  const out = [];
  let cursor = null;
  for (;;) {
    const q = new URLSearchParams({ token_id: token, interval: 'max', bucket_seconds: bucket });
    if (cursor) q.set('cursor', cursor);
    const r = await fetch(`${DATA_API}/v2/prices-history?${q}`);
    if (!r.ok) throw new Error(`price history failed (HTTP ${r.status})`);
    const d = await r.json();
    for (const pt of d.data || []) out.push([Number(pt.timestamp), Number(pt.price)]);
    cursor = d.pagination?.next_cursor;
    if (!d.pagination?.has_more || !cursor) return out;
  }
}

class TradeLoader {
  constructor(conditionId) {
    this.cid = conditionId; this.trades = []; this.cursor = null; this.done = false;
    this.oldest = Infinity; this.queue = Promise.resolve();
  }
  /* Page back until a trade older than `ts` is loaded (or there are no more). Calls are serialized. */
  ensureBack(ts, onPage) {
    this.queue = this.queue.then(async () => {
      while (!this.done && this.oldest >= ts) {
        const q = new URLSearchParams({ condition: this.cid, limit: 1000, taker_only: 'true' });
        if (this.cursor) q.set('cursor', this.cursor);
        const r = await fetch(`${DATA_API}/v2/trades?${q}`);
        if (!r.ok) throw new Error(`trades failed (HTTP ${r.status})`);
        const d = await r.json();
        for (const t of d.data || []) {
          const tt = Number(t.timestamp);
          this.trades.push([tt, Number(t.size), Number(t.price)]);
          if (tt < this.oldest) this.oldest = tt;
        }
        this.cursor = d.pagination?.next_cursor;
        if (!d.data?.length || !d.pagination?.has_more || !this.cursor) this.done = true;
        onPage?.(this.trades.length);
      }
    });
    return this.queue;
  }
  /* First day whose trades are all loaded */
  coveredFrom() { return this.done ? '0000-00-00' : this.oldest === Infinity ? '9999-99-99' : addDays(dayOf(this.oldest), 1); }
}

function buildLiveSeries(live) {
  const { closes, samples, loader } = live;
  const vol = new Map();
  for (const [t, size, price] of loader.trades) {
    const d = dayOf(t);
    const v = vol.get(d) || [0, 0];
    v[0] += size * price; v[1] += size;
    vol.set(d, v);
  }
  const days = [...closes.keys(), ...samples.keys(), ...vol.keys()].sort();
  if (!days.length) return { dates: [], rows: [] };
  const covered = loader.coveredFrom();
  const dates = [], rows = [];
  let prev = null;
  for (let d = days[0]; d <= days[days.length - 1]; d = addDays(d, 1)) {
    const ps = samples.get(d) || [];
    let close = closes.has(d) ? closes.get(d) : ps.length ? ps[ps.length - 1] : null;
    let high, low;
    if (close != null) { high = Math.max(...ps, close); low = Math.min(...ps, close); prev = close; }
    else if (prev != null) close = high = low = prev;
    else close = high = low = NaN;
    const v = vol.get(d) || [0, 0];
    const known = d >= covered;
    dates.push(d);
    rows.push([close, high, low, known ? v[0] : NaN, known ? v[1] : NaN]);
  }
  return { dates, rows };
}

async function loadLive(gm, status) {
  const token = JSON.parse(gm.clobTokenIds)[0];
  const start = parseDt(gm.startDate) ?? parseDt(gm.createdAt);
  const isOpen = !gm.closed;
  const end = isOpen ? Date.now() / 1000 - SETTLE : (parseDt(gm.closedTime) ?? parseDt(gm.endDate));
  if (!token || start == null || end == null) throw new Error('market has no token or dates');
  status('Loading prices…');
  const [d0, d1] = [dayOf(Math.floor(start)), dayOf(Math.ceil(end))];
  const closes = new Map(), samples = new Map();
  const [daily, half] = await Promise.all([fetchBuckets(token, 86400), fetchBuckets(token, 43200)]);
  for (const [t, p] of daily) { const d = dayOf(t - 1); if (d >= d0 && d <= d1) closes.set(d, p); }
  for (const [t, p] of half) {
    const d = dayOf(t - 1);
    if (d >= d0 && d <= d1) { if (!samples.has(d)) samples.set(d, []); samples.get(d).push(p); }
  }
  let yes = null;
  try { yes = Number(JSON.parse(gm.outcomePrices)[0]); } catch { /* no prices */ }
  const resolved = gm.closed && (gm.umaResolutionStatus === 'resolved' || yes === 0 || yes === 1);
  const ev = gm._event;
  const m = {
    id: gm.conditionId, title: gm.question, event: ev?.title || '', eventSlug: ev?.slug || '',
    volume: Number(gm.volumeNum) || null, label: resolved ? yes : null,
    closed: gm.closed ? dayOf(end) : null, isOpen, endDate: gm.endDate ? dayOf(parseDt(gm.endDate)) : null,
    currentYes: yes, split: null, live: true,
  };
  return { m, closes, samples, loader: new TradeLoader(gm.conditionId) };
}

/* ---------- model ---------- */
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

/* ---------- selection ---------- */
let selectToken = 0;
function showHeader(m) {
  $('m-title').textContent = m.title;
  $('m-event').textContent = m.event || '';
  const link = m.eventSlug ? ` · <a href="https://polymarket.com/event/${encodeURIComponent(m.eventSlug)}" target="_blank" rel="noopener">Polymarket ↗</a>` : '';
  const when = m.isOpen ? `open, ends ${esc(m.endDate || '?')}` : `closed ${esc(m.closed || '?')}`;
  const days = m.nDays != null ? ` · ${m.nDays} days` : '';
  $('m-meta').innerHTML = `${m.live ? '<span class="tag">live from Polymarket</span>' : ''}${usd(m.volume)} volume${days} · ${when}${link}`;
}

async function selectDataset(m, scrollIntoView = false) {
  const token = ++selectToken;
  history.replaceState(null, '', `#${m.id}`);
  state.view = { m, series: null };
  renderRows();
  if (scrollIntoView) {
    const i = state.filtered.indexOf(m);
    if (i >= 0) $('list').scrollTop = Math.max(0, i * ROW_H - 100);
  }
  showHeader(m);
  let series;
  try {
    series = await loadSeries(m.id);
  } catch (e) {
    $('m-meta').textContent += ` · failed to load history (${e.message})`;
    return;
  }
  if (token !== selectToken) return;  // a newer selection won
  series.filled = filledRows(series.rows);
  state.view.series = series;
  state.cut = state.model?.info.cut_frac ?? 0.2;
  $('cut').value = state.cut;
  await render();
}

async function selectLive(gm) {
  const token = ++selectToken;
  const status = msg => { if (token === selectToken) $('url-status').textContent = msg; };
  const ds = state.byId.get(gm.conditionId);
  if (ds) {   // already in the dataset: use the stored history (and its split)
    status('This market is in the dataset, showing the stored history.');
    return selectDataset(ds, true);
  }
  try {
    const live = await loadLive(gm, status);
    if (token !== selectToken) return;
    history.replaceState(null, '', `#live=${gm.conditionId}`);
    state.view = { m: live.m, live, series: null };
    renderRows();
    showHeader(live.m);
    state.cut = live.m.isOpen ? 0 : (state.model?.info.cut_frac ?? 0.2);
    $('cut').value = state.cut;
    status('');
    await render();
  } catch (e) {
    status(`Couldn't load this market: ${e.message}`);
    console.error(e);
  }
}

async function lookupUrl(text) {
  const status = msg => { $('url-status').textContent = msg; };
  $('url-pick').hidden = true;
  const p = parsePolymarketInput(text);
  if (!p) { status('Paste a polymarket.com/event/… link (or a market\'s condition ID).'); return; }
  status('Looking up market…');
  let markets;
  try { markets = await findMarkets(p); } catch (e) { status(e.message); return; }
  if (!markets.length) { status('No market found for that link.'); return; }
  state.urlMarkets = markets;
  if (markets.length > 1) {
    $('url-pick').innerHTML = markets.map((m, i) =>
      `<option value="${i}">${esc(m.groupItemTitle || m.question)} · ${usd(Number(m.volumeNum) || 0)}${m.closed ? ' · closed' : ''}</option>`).join('');
    $('url-pick').hidden = false;
  }
  await selectLive(markets[0]);
}

/* ---------- rendering ---------- */
async function render() {
  const v = state.view;
  if (!v) return;
  const token = selectToken;
  const m = v.m, info = state.model?.info;

  if (v.live) {   // make sure trades cover the model's window before predicting
    let s = buildLiveSeries(v.live);
    for (let pass = 0; pass < 3 && s.dates.length; pass++) {
      const keep = keepDays(s.dates.length, state.cut);
      const first = s.dates[Math.max(0, keep - (info?.window ?? 100))];
      if (v.live.loader.coveredFrom() <= first) break;
      $('url-status').textContent = 'Loading trades…';
      try {
        await v.live.loader.ensureBack(dayStart(first), n => { if (token === selectToken) $('url-status').textContent = `Loading trades… ${n.toLocaleString()}`; });
      } catch (e) {
        $('url-status').textContent = `Couldn't load trades: ${e.message}`;
        return;
      }
      if (token !== selectToken) return;
      s = buildLiveSeries(v.live);
    }
    $('url-status').textContent = '';
    s.filled = filledRows(s.rows);
    v.series = s;
    m.nDays = s.dates.length;
    showHeader(m);
  }
  const s = v.series;
  if (!s || !s.dates.length) { $('m-meta').textContent += ' · no price history yet'; return; }
  const n = s.dates.length;
  const keep = keepDays(n, state.cut);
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
  $('c-pred').className = `v ${p == null ? '' : p > 0.5 ? 'yes' : 'no'}`;
  $('c-pred').textContent = p == null ? '–' : p > 0.5 ? 'YES' : 'NO';
  const correct = p != null && (m.label === 0 || m.label === 1) ? ((p > 0.5) === (m.label === 1)) : null;
  $('c-prob').textContent = p == null ? predNote :
    `P(YES) ${pct(p)}` + (correct == null ? '' : correct ? ' · correct' : ' · wrong') + (predNote ? ` · ${predNote}` : '');
  if (m.isOpen) {
    $('c-actual').className = 'v';
    $('c-actual').textContent = 'Open';
    $('c-actual-s').textContent = `market at ${pct(m.currentYes)}${m.endDate ? ` · ends ${m.endDate}` : ''}`;
  } else {
    $('c-actual').className = `v ${m.label === 1 ? 'yes' : m.label === 0 ? 'no' : ''}`;
    $('c-actual').textContent = outcomeName(m.label);
    $('c-actual-s').textContent = m.closed ? `closed ${m.closed}` : '';
  }
  const lastClose = keep >= 1 ? s.filled[keep - 1][0] : null;
  $('c-last').textContent = pct(lastClose);
  $('c-last-s').textContent = keep >= 1 ? `${s.dates[keep - 1]} · baseline says ${lastClose > 0.5 ? 'YES' : 'NO'}` : '';
  if (m.live) {
    $('c-split').textContent = 'Not in dataset';
    $('c-split-s').textContent = 'loaded live, never trained on';
  } else {
    $('c-split').textContent = m.split ? (m.split === 'val' ? 'Validation' : 'Training') : '–';
    $('c-split-s').textContent = m.split === 'train' ? 'seen during training' : m.split === 'val' ? 'never trained on' :
      state.split.size ? 'not used (too short or unlabeled)' : 'no split.json loaded';
  }

  drawCharts(m, s, keep, p);
  renderTable(s, keep);
}

/* Shaded bands (hidden from the model, future) with a divider and caption at their left edge */
const bands = {
  id: 'bands',
  beforeDatasetsDraw(chart) {   // bands live on chart.$bands (Chart.js's option resolver mangles plain objects)
    const { ctx, chartArea: a, scales: { x } } = chart;
    const L = chart.data.labels.length;
    const step = L > 1 ? x.getPixelForValue(1) - x.getPixelForValue(0) : 0;
    const edge = i => i <= 0 ? a.left : i >= L ? a.right : x.getPixelForValue(i - 1) + step / 2;
    ctx.save();
    for (const b of chart.$bands || []) {
      if (b.from >= Math.min(b.to ?? L, L)) continue;
      const x0 = edge(b.from), x1 = edge(b.to ?? L);
      ctx.fillStyle = css('--hidden-band');
      ctx.fillRect(x0, a.top, x1 - x0, a.bottom - a.top);
      if (b.label) {
        ctx.strokeStyle = css('--text-secondary');
        ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.moveTo(x0, a.top); ctx.lineTo(x0, a.bottom); ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = css('--text-secondary');
        ctx.font = '12px system-ui, sans-serif';
        ctx.fillText(b.label, x0 + 6, a.top + 14);
      }
    }
    ctx.restore();
  },
};

function drawCharts(m, s, keep, p) {
  const n = s.dates.length;
  const close = s.filled.map(r => r[0]);
  const accent = css('--accent'), predicted = css('--predicted');
  const text = css('--text-primary'), text2 = css('--text-secondary'), grid = css('--grid');

  // Open markets: extend the x axis to the end date (daily up to FUTURE_DAYS_MAX, then one jump)
  const labels = s.dates.slice();
  if (m.isOpen && m.endDate && m.endDate > s.dates[n - 1]) {
    for (let d = addDays(s.dates[n - 1], 1), k = 0; d <= m.endDate && k < FUTURE_DAYS_MAX; d = addDays(d, 1), k++) labels.push(d);
    if (labels[labels.length - 1] !== m.endDate) labels.push(`${m.endDate} (end)`);
  }
  const L = labels.length;
  const pad = arr => arr.concat(Array(L - arr.length).fill(null));

  const seen = pad(close.map((v, i) => i < keep ? v : null));
  const actual = pad(close.map((v, i) => i >= keep - 1 && keep >= 1 && keep < n ? v : null));
  const resolved = (m.label === 0 || m.label === 1 || m.label === 0.5) ? m.label : null;
  const outcome = pad(close.map((_, i) => i === n - 1 ? resolved : null));
  const target = L - 1;   // forecast ends at the last day (closed) or the end date (open)
  const forecast = Array.from({ length: L }, (_, i) =>
    p == null ? null : i === keep - 1 ? close[keep - 1] : i === target ? p : null);

  const datasets = [
    { label: 'Price seen by model', data: seen, borderColor: text, backgroundColor: text, borderWidth: 2, pointRadius: 0, tension: 0 },
    { label: 'Actual price (hidden)', data: actual, borderColor: accent, backgroundColor: accent, borderWidth: 2, pointRadius: 0, tension: 0 },
    { label: m.isOpen ? 'Not resolved yet' : `Resolved ${outcomeName(resolved)}`, data: outcome, borderColor: css('--surface-1'), backgroundColor: accent,
      pointRadius: 6, pointHoverRadius: 8, borderWidth: 2, showLine: false },
    { label: p == null ? 'CNN forecast (none)' : `CNN forecast P(YES) ${pct(p)}`, data: forecast, borderColor: predicted,
      backgroundColor: predicted, borderWidth: 2, borderDash: [6, 4], spanGaps: true, tension: 0,
      pointRadius: forecast.map((v, i) => i === target && v != null ? 7 : 0), pointStyle: 'triangle', pointHoverRadius: 8 },
  ];
  if (keep >= n) datasets.splice(1, 1);   // nothing hidden: no actual branch
  if (resolved == null) datasets.splice(datasets.findIndex(d => d.data === outcome), 1);

  const bandList = [
    { from: keep, to: n, label: keep < n ? `hidden from model (${n - keep} d)` : null },
    { from: n, to: L, label: L > n ? 'future' : null },
  ];
  const pctTick = v => `${Math.round(v * 100)}%`;
  const baseX = { ticks: { color: text2, maxTicksLimit: 8, maxRotation: 0 }, grid: { display: false }, border: { color: grid } };

  if (!charts.price) {
    charts.price = new Chart($('price-chart'), {
      type: 'line',
      data: { labels, datasets },
      plugins: [bands],
      options: {
        animation: false, maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
        scales: {
          x: baseX,
          y: { min: 0, max: 1, ticks: { color: text2, callback: pctTick, stepSize: 0.25 }, grid: { color: grid }, border: { display: false } },
        },
        plugins: {
          legend: { labels: { color: text, usePointStyle: true, boxHeight: 6 } },
          tooltip: {
            filter: item => item.raw != null,
            callbacks: { label: c => `${c.dataset.label.split(' P(')[0]}: ${pct(c.raw)}` },
          },
        },
      },
    });
  } else {
    charts.price.data.labels = labels;
    charts.price.data.datasets = datasets;
  }
  charts.price.$bands = bandList;
  charts.price.update();

  const vol = pad(s.rows.map(r => Number.isNaN(r[3]) ? null : r[3]));
  const volColors = vol.map((_, i) => i < keep ? text2 : accent);
  const volBands = [{ from: keep, to: n }, { from: n, to: L }];
  if (!charts.vol) {
    charts.vol = new Chart($('vol-chart'), {
      type: 'bar',
      data: { labels, datasets: [{ label: 'Volume', data: vol, backgroundColor: volColors, borderRadius: 2, barPercentage: 0.9, categoryPercentage: 1 }] },
      plugins: [bands],
      options: {
        animation: false, maintainAspectRatio: false,
        scales: {
          x: { ...baseX, ticks: { display: false } },
          y: { ticks: { color: text2, maxTicksLimit: 3, callback: v => usd(v) }, grid: { color: grid }, border: { display: false } },
        },
        plugins: { legend: { display: false },
          tooltip: { callbacks: { label: c => `Volume ${usd(c.raw)}` } } },
      },
    });
  } else {
    charts.vol.data.labels = labels;
    charts.vol.data.datasets[0].data = vol;
    charts.vol.data.datasets[0].backgroundColor = volColors;
  }
  charts.vol.$bands = volBands;
  charts.vol.update();
  const unknown = s.rows.findIndex(r => !Number.isNaN(r[3]));
  $('vol-label').textContent = 'Volume per day (USD)' +
    (m.live && unknown > 0 ? ` · loaded from ${s.dates[unknown]} (the model only needs its ${state.model?.info.window ?? 100}-day window)` : '');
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
  if (row) { $('url-pick').hidden = true; $('url-status').textContent = ''; selectDataset(state.filtered[Number(row.dataset.i)]); }
});
$('list').addEventListener('keydown', e => {
  if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
  e.preventDefault();
  const i = state.filtered.indexOf(state.view?.m) + (e.key === 'ArrowDown' ? 1 : -1);
  if (i >= 0 && i < state.filtered.length) selectDataset(state.filtered[i], true);
});
$('url-form').addEventListener('submit', e => { e.preventDefault(); lookupUrl($('url').value); });
$('url-pick').addEventListener('change', () => selectLive(state.urlMarkets[Number($('url-pick').value)]));
let cutTimer = null;
$('cut').addEventListener('input', () => {
  state.cut = Number($('cut').value);
  clearTimeout(cutTimer);
  cutTimer = setTimeout(render, state.view?.live ? 150 : 0);   // live markets may need more trades
});
$('cut-reset').addEventListener('click', () => {
  state.cut = state.view?.m.isOpen ? 0 : (state.model?.info.cut_frac ?? 0.2);
  $('cut').value = state.cut;
  render();
});
window.addEventListener('hashchange', fromHash);

init().catch(e => { $('count').textContent = `Failed to load: ${e.message}`; console.error(e); });
