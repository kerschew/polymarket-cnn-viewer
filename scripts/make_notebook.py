"""Builds notebook/market_cnn.ipynb from the election notebook: any market list, plus a web-export cell.

Usage: python3 scripts/make_notebook.py SRC.ipynb
"""
import json, os, sys

src = sys.argv[1]
out = os.path.join(os.path.dirname(__file__), '..', 'notebook', 'market_cnn.ipynb')
nb = json.load(open(src))
cells = nb['cells']

def src_of(i):
    return ''.join(cells[i]['source'])

def set_src(i, text):
    cells[i]['source'] = text.splitlines(keepends=True)

def sub(i, old, new):
    s = src_of(i)
    assert old in s, (i, old)
    set_src(i, s.replace(old, new))

# 0: intro
sub(0, '# Election-market CNN\n\nPredicts the final YES outcome (1 or 0) of a Polymarket election market',
       '# Market CNN\n\nPredicts the final YES outcome (1 or 0) of a Polymarket market')
sub(0, "- `DATA_DIR/us_election_markets_2024_2026.csv`: the market list with the labels",
       "- `DATA_DIR/LIST_FILE`: the market list with the labels (politics: `polymarket_closed_politics_markets.csv`, "
       "elections: `us_election_markets_2024_2026.csv`)")
set_src(0, src_of(0).rstrip('\n') + '\n\n**Website:** the last cell exports the best checkpoint to `CKPT_DIR/RUN_NAME/web/` '
        '(`model.onnx`, `model.json`, `split.json`) and, on Colab, also downloads them as `model_export.zip`. Unzip that into the viewer repo\'s `model/` folder.\n')

# 2: config
sub(2, "    DATA_DIR='/content/drive/MyDrive/polymarket_election_markets',  # folder holding the CSVs\n",
       "    DATA_DIR='/content/drive/MyDrive/Colab Notebooks/DL_Project/all_politics_data',  # folder holding the CSVs\n"
       "    LIST_FILE='polymarket_closed_politics_markets.csv',  # elections: 'us_election_markets_2024_2026.csv'\n"
       "    GROUP_COL=None,        # column grouping sibling markets for the split; None -> event_id or event_slug\n"
       "    CACHE=None,            # parsed-series cache file; None -> DATA_DIR/series_cache.pkl\n")

# 3: load
sub(3, "markets = pd.read_csv(os.path.join(CFG['DATA_DIR'], 'us_election_markets_2024_2026.csv'))",
       "markets = pd.read_csv(os.path.join(CFG['DATA_DIR'], CFG['LIST_FILE']))")
sub(3, "markets = markets.reset_index(drop=True)\n",
       "markets = markets.reset_index(drop=True)\n"
       "# Sibling markets (one event) share a group; markets without an event are their own group\n"
       "GROUP_COL = CFG['GROUP_COL'] or ('event_id' if 'event_id' in markets else 'event_slug')\n"
       "markets['group'] = markets[GROUP_COL].astype('string').fillna(markets.market_id)\n")
sub(3, "f\"{markets.event_id.nunique()} events\")", "f\"{markets.group.nunique()} events ({GROUP_COL})\")")
sub(3, "CACHE = os.path.join(CFG['DATA_DIR'], 'series_cache.pkl')",
       "CACHE = CFG['CACHE'] or os.path.join(CFG['DATA_DIR'], 'series_cache.pkl')")

# 5: split by group
sub(5, "groups=meta.event_id", "groups=meta.group")
sub(5, "assert not set(meta.event_id[tr_mask]) & set(meta.event_id[va_mask])",
       "assert not set(meta.group[tr_mask]) & set(meta.group[va_mask])")
sub(5, "meta.event_id[m].nunique()", "meta.group[m].nunique()")

# 10 (markdown) stays; add the export cell
export = r'''# 11. Export the best checkpoint for the website (onnxruntime-web runs it in the browser)
#     Writes CKPT_DIR/web/{model.onnx, model.json, split.json}; copy them into the viewer repo's model/ folder.
import subprocess, datetime
for pkg in ['onnx', 'onnxruntime', 'onnxscript']:
    try:
        __import__(pkg)
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', pkg], check=True)
import onnxruntime as ort

WEB = os.path.join(CKPT_DIR, 'web')
os.makedirs(WEB, exist_ok=True)
ck = torch.load(BEST, map_location='cpu', weights_only=False)
export_model = new_model().cpu()
export_model.load_state_dict(ck['model'])
export_model.eval()
onnx_path = os.path.join(WEB, 'model.onnx')
dummy = torch.from_numpy(X[:2])
kw = dict(input_names=['x'], output_names=['logit'], opset_version=17,
          dynamic_axes={'x': {0: 'batch'}, 'logit': {0: 'batch'}})
try:
    torch.onnx.export(export_model, dummy, onnx_path, dynamo=False, **kw)
except TypeError:   # older torch without the dynamo switch
    torch.onnx.export(export_model, dummy, onnx_path, **kw)

# Check ONNX matches PyTorch
sample = torch.from_numpy(X[:256])
with torch.no_grad():
    ref = export_model(sample).numpy()
got = ort.InferenceSession(onnx_path).run(None, {'x': sample.numpy()})[0].reshape(-1)
print(f'ONNX vs PyTorch max |diff| {np.abs(ref - got).max():.2e}')
assert np.allclose(ref, got, atol=1e-4)

h = ck['history'][-1] if ck['history'] else {}
info = dict(
    features=FEATURES, window=CFG['WINDOW'], cut_frac=CFG['CUT_FRAC'], min_days=CFG['MIN_DAYS'],
    log1p_features=[3, 4], pad='left: prices repeat the first visible value, volumes 0',
    run_name=CFG['RUN_NAME'], list_file=CFG['LIST_FILE'], best_epoch=ck['epoch'],
    val_acc=float(ck['best_acc']), val_bal_acc=h.get('val_bal_acc'), train_acc=h.get('train_acc'),
    exported_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
)
with open(os.path.join(WEB, 'model.json'), 'w') as f:
    json.dump(info, f, indent=1)
with open(os.path.join(WEB, 'split.json'), 'w') as f:
    json.dump({'train': sorted(train_ids), 'val': sorted(val_ids)}, f)
os.sync()
print('exported ->', WEB)
for name in sorted(os.listdir(WEB)):
    print(f'  {name:<12} {os.path.getsize(os.path.join(WEB, name)):>10,} bytes')

# Colab uploads Drive writes in the background, so new files can take minutes to appear on
# drive.google.com. Download the three files directly as well, as model_export.zip.
if IN_COLAB:
    import shutil
    from google.colab import files
    zip_path = shutil.make_archive('/content/model_export', 'zip', WEB)
    files.download(zip_path)
    print('downloading', zip_path, '- unzip it into the viewer repo\'s model/ folder')
'''
cells.append({'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': export.splitlines(keepends=True)})
json.dump(nb, open(out, 'w'), indent=1)
print('wrote', os.path.abspath(out))
