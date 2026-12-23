import json, sys
import numpy as np
sys.path.insert(0, '/opt/ink3d')
from ink3d.infer import open_output, load_umbilicus
from ink3d.volume import umbilicus_xy_at, Volume
s = sys.argv[1]
line = [l.split() for l in open('/o/slab/boxes.tsv') if l.startswith(s + ' ')][0]
z0, y0, x0, z1, y1, x1 = map(int, line[2:])
sl = np.s_[z0:z1, y0:y1, x0:x1]
R = {}
for k in ('new', 'old'):
    ink, cov, attrs = open_output(f'/j/z/{k}/{s}.zarr')
    R[k] = (np.asarray(ink[sl]).astype(np.float32), np.asarray(cov[sl]) > 0, attrs['ink3d']['entry'])
ct = Volume(line[1], 0).read(z0, y0, x0, z1 - z0, y1 - y0, x1 - x0)
(ia, ca, ea), (ib, cb, eb) = R['new'], R['old']
both = ca & cb; un = ca | cb
c = {k: umbilicus_xy_at(load_umbilicus(f'/opt/ink3d/data/umb/{d}/{s}.json'), z0 + 64) for k, d in (('new', 'handmade'), ('old', 'estimated_core'))}
um = 8.64 if '8.640um' in line[1] else 9.362
print(json.dumps({'scroll': s, 'box': [z0, y0, x0, z1, y1, x1], 'entry_settings': [ea, eb], 'ct_nonzero': round(float((ct > 0).mean()), 4),
    'coverage_new': round(float(ca.mean()), 4), 'coverage_old': round(float(cb.mean()), 4),
    'ink_max_new': int(ia.max()), 'ink_mean_new_on_coverage': round(float(ia[ca].mean() / 255), 4), 'ink_mean_old_on_coverage': round(float(ib[cb].mean() / 255), 4),
    'written_voxels_that_change': round(float((ca ^ cb).sum() / max(un.sum(), 1)), 4),
    'voxels_identical_within_1': round(float((np.abs(ia - ib) <= 1)[un].mean()), 4),
    'ink_corr_where_both': round(float(np.corrcoef(ia[both], ib[both])[0, 1]), 4) if both.sum() > 100 else None,
    'axis_distance_mm': round(float(np.linalg.norm(c['new'] - c['old']) * um / 1000), 2)}))
