"""PHerc0211 unseen-scroll check without the surface model's training windows: drop every rendered mesh point that a crop
touching an atlas-mini-h-allowed training window of this scan could produce (same superset rule as bench/overlap2877.py),
then recompute Pearson / AUC of our output (bench/render_seg.py render.npz) against the official reader-v3 map.
  python bench/overlap0211.py RENDER_NPZ WINDOWS_JSON"""
import sys, json, re, urllib.request, numpy as np, tifffile
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from pathlib import Path
from ink3d import tifxyz
S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
seg = "20261028201525-crop1711-lines123-v9"; sample = "PHerc0211"; volid = "20250821151803"
cache = Path('cache_0211'); cache.mkdir(parents=True, exist_ok=True)
xml = urllib.request.urlopen(f"{S3}/?list-type=2&prefix={sample}/segments/{seg}/").read().decode()
keys = re.findall(r"<Key>([^<]+)</Key>", xml)
mesh = sorted({k.rsplit('/', 1)[0] for k in keys if f"-on-{volid}" in k and k.endswith('x.tif') and 'intermediate' not in k})[0]
rvk = [k for k in keys if volid in k and 'reader-v3' in k and k.endswith('.tif') and 'downsampled' not in k][0]
xyz, s, _ = tifxyz.read(tifxyz.fetch(f"{S3}/{mesh}", cache / 'mesh'))
H, W = xyz.shape[:2]
r0, r1, c0, c1, ds = 0, 1720, 3500, 6000, 2
from ink3d.tifxyz import canvas_to_grid, _bilinear
yy, xx = np.meshgrid(np.arange(r0, r1, ds), np.arange(c0, c1, ds), indexing='ij')
P = _bilinear(xyz, canvas_to_grid(yy, H, s), canvas_to_grid(xx, W, s))[..., ::-1]
f = cache / 'rv3.tif'
if not f.exists(): f.write_bytes(urllib.request.urlopen(f"{S3}/{rvk}").read())
ref = tifffile.imread(f).astype(np.float32)[r0:r1:ds, c0:c1:ds]
R = np.load(sys.argv[1])
bmax, ok = R['bmax'], R['ok']
h = min(ok.shape[0], ref.shape[0], P.shape[0]); w = min(ok.shape[1], ref.shape[1], P.shape[1])
bmax, ok, ref, P = bmax[:h, :w], ok[:h, :w], ref[:h, :w], P[:h, :w]
m = ok & np.isfinite(bmax) & np.isfinite(P).all(-1)
Wn = json.load(open(sys.argv[2]))
low = np.array([w_['low'][::-1] for w_ in Wn if volid in w_['scan']], float)
Z = P[m]; near = np.zeros(len(Z), bool)
for i in range(0, len(Z), 4096):
    z = Z[i:i+4096, None, :]; near[i:i+4096] = ((z > low[None]-256) & (z < low[None]+128+256)).all(-1).any(-1)
rv = ref[m]; bv = bmax[m]
def auc(y, s):
    o = np.argsort(s, kind='mergesort'); r = np.empty(len(s)); r[o] = np.arange(1, len(s)+1); n1 = y.sum(); return float((r[y].sum() - n1*(n1+1)/2) / (n1*(len(y)-n1)))
def stats(sel):
    lab = rv[sel] > np.percentile(rv[sel], 85)
    return {'points': int(sel.sum()), 'pearson_max': float(np.corrcoef(rv[sel], bv[sel])[0, 1]), 'auc_vs_mesh_top15_max': auc(lab, bv[sel])}
out = {'windows_on_scan': int(len(low)), 'all': stats(np.ones(len(Z), bool)), 'kept': stats(~near) if (~near).sum() > 1000 else None, 'kept_fraction': float((~near).mean())}
print(json.dumps(out, indent=1))
