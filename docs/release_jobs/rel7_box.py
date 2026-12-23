import json, sys
import numpy as np
sys.path.insert(0, '/opt/ink3d')
from ink3d.infer import load_umbilicus
from ink3d.volume import umbilicus_xy_at
man = json.load(open('/opt/ink3d/data/reserved_manifest.json'))['scrolls']
for s in ('PHerc0191', 'PHerc0257', 'PHerc0268', 'PHerc1218', 'PHerc1447', 'PHerc1545'):
    u = load_umbilicus(f'/opt/ink3d/data/umb/handmade/{s}.json'); r = man[s]
    z0 = int(round((r['z_reserved_exact'] + u[:, 0].max()) / 2 / 128)) * 128
    y, x = umbilicus_xy_at(u, z0 + 64)
    y0 = int(y // 128) * 128; x0 = int(round((x - 768) / 128)) * 128
    print(s, r['volume'], z0, y0, x0, z0 + 128, y0 + 128, x0 + 1536)
