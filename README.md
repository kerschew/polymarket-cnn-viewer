# Polymarket CNN viewer

A static site (GitHub Pages) for browsing closed Polymarket politics markets and comparing a CNN's forecast with what actually happened.

Pick a market in the sidebar. The chart shows:
- the daily price the model sees, up to the cut;
- the actual price over the hidden part of the series, ending at the resolved outcome;
- the CNN's forecast, a dashed line from the last visible price to its P(YES).

**Any live market:** paste a Polymarket link (`polymarket.com/event/…`, or a condition ID) into the bar at the top. The page builds the market's daily rows in the browser the same way `build_daily.py` built the dataset:
- closes from 1-day midpoint buckets and high/low from 12-hour buckets (Data API `/v2/prices-history`);
- volume and shares from taker trades (`/v2/trades`).

Trades come newest first, so only enough pages are fetched to cover the model's 100-day window; older days show no volume. For an open market, the model sees everything up to now, and the forecast runs to the market's end date. Event links with several markets get a picker. A market that is already in the dataset uses its stored history.

The model runs in the browser with [onnxruntime-web](https://onnxruntime.ai/docs/get-started/with-javascript/web.html). That is why the "hidden from the model" slider can move the cut and re-run the prediction live. The model was trained at one cut (shown in the footer), so other cuts are out of distribution.

## Layout

| Path | What |
|------|------|
| `index.html`, `app.js`, `style.css` | the site (Chart.js and onnxruntime-web from jsDelivr) |
| `data/markets.json` | sidebar index: id, title, event, days, volume, label, close date |
| `data/series/{market_id}.csv` | one daily history per market: date, close, high, low, volume, shares_traded |
| `model/model.onnx`, `model/model.json`, `model/split.json` | exported model, its preprocessing settings, and the train/validation split |
| `notebook/market_cnn.ipynb` | Colab training notebook; its last cell writes the three `model/` files |
| `scripts/build_data.py` | rebuilds `data/` from the market list folder |
| `scripts/make_notebook.py` | regenerates the notebook from the original election notebook |

## Updating the model

1. In Colab, run `notebook/market_cnn.ipynb` through the final export cell.
2. The export cell downloads `model_export.zip` to your browser (the same files also go to `CKPT_DIR/RUN_NAME/web/` on Drive, which can take minutes to sync). Unzip it into `model/`.
3. Commit and push.

The model committed now is a 4-epoch CPU test run (`run_name: localtest`), only there to exercise the site.

## Updating the data

```bash
python3 scripts/build_data.py ~/Desktop/polymarket_closed_politics_markets polymarket_closed_politics_markets.csv
```

## Running locally

```bash
python3 -m http.server 8000   # then open http://localhost:8000
```

Opening `index.html` as a file won't work, because the page fetches its data.

## Preprocessing parity

`app.js` reproduces the notebook's preprocessing:
- forward-fill, then back-fill, prices;
- keep `floor(n × (1 − cut))` days, then the last `window` of them;
- apply `log1p` to volume and shares;
- left-pad to `window`.

Checked against Python and onnxruntime on 586 market/cut pairs: inputs differ by at most 1e-6, P(YES) by at most 1e-7.
