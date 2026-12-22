import sys, numpy as np, torch
sys.path.insert(0, '/home/ubuntu/code')
from vesuvius.ink_detection.inference.infer import normalize_flat_patch
rng = np.random.default_rng(0)
x = np.zeros((17, 384, 384), np.float32); x[:, 50:300, 20:350] = rng.gamma(3, 30, (17, 250, 330)).clip(0, 255).round()
ref = normalize_flat_patch(x.copy(), "tifxyz_robust")
print('ref stats', float(ref.min()), float(ref.max()), float(np.median(ref)))
v = x.ravel(); lo, hi = np.percentile(v, [1, 99]); c = np.clip(v, lo, hi); med = np.median(c); mad = np.median(np.abs(c - med))
for name, y in [('clip_mad1.4826', (c - med) / (1.4826 * mad)), ('clip_mad', (c - med) / mad), ('noclip_mad1.4826', (v - np.median(v)) / (1.4826 * np.median(np.abs(v - np.median(v)))))]:
    print(name, float(np.abs(y.reshape(ref.shape) - ref).max()))
# linear fit
a, b = np.polyfit(v, ref.ravel(), 1); print('linear fit ref = a*x+b', a, b, 'resid', float(np.abs(a * v + b - ref.ravel()).max()), 'lo hi med', lo, hi, med, mad)
