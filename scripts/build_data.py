"""Builds the site's data/ folder from a market list and its per-market daily CSVs.

  data/markets.json        index for the sidebar (one row per market with history)
  data/series/{id}.csv     one daily history per market (date, close, high, low, volume, shares_traded)

Usage: python3 scripts/build_data.py [SRC_DIR] [LIST_FILE]
Defaults: ~/Desktop/polymarket_closed_politics_markets, polymarket_closed_politics_markets.csv
"""
import csv, json, os, shutil, sys

SRC = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else '~/Desktop/polymarket_closed_politics_markets')
LIST = sys.argv[2] if len(sys.argv) > 2 else 'polymarket_closed_politics_markets.csv'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
SERIES = os.path.join(OUT, 'series')
os.makedirs(SERIES, exist_ok=True)

def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None

rows = [r for r in csv.DictReader(open(os.path.join(SRC, LIST), newline=''))
        if r.get('has_history') == 'True' and os.path.exists(os.path.join(SRC, f"{r['market_id']}_daily.csv"))]
rows.sort(key=lambda r: -(num(r.get('volume_usd')) or 0))

events, event_idx, markets = [], {}, []
for r in rows:
    ev = (r.get('event_title') or '', r.get('event_slug') or '')
    if ev not in event_idx:
        event_idx[ev] = len(events)
        events.append(ev)
    label = num(r.get('yes_final_price')) if r.get('resolved') == 'True' else None
    vol = num(r.get('volume_usd'))
    markets.append([
        r['market_id'], r.get('title') or r.get('question') or '', event_idx[ev],
        int(r['n_days']) if r.get('n_days') else None,
        round(vol) if vol is not None else None,
        label,
        (r.get('closed_time') or '')[:10],
    ])

wanted = {f"{m[0]}.csv" for m in markets}
for name in os.listdir(SERIES):          # drop markets no longer in the list
    if name not in wanted:
        os.remove(os.path.join(SERIES, name))
copied = 0
for m in markets:
    src, dst = os.path.join(SRC, f'{m[0]}_daily.csv'), os.path.join(SERIES, f'{m[0]}.csv')
    if not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(src):
        shutil.copy2(src, dst)
        copied += 1

index = dict(source=LIST,
             fields=['id', 'title', 'event', 'n_days', 'volume_usd', 'label', 'closed'],
             event_fields=['title', 'slug'],
             events=events, markets=markets)
with open(os.path.join(OUT, 'markets.json'), 'w') as f:
    json.dump(index, f, separators=(',', ':'))
print(f'{len(markets)} markets, {len(events)} events, {copied} CSVs copied -> {os.path.abspath(OUT)}')
